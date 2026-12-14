/*
Parallel Programming HW06: CUDA Ray Tracing
Author: Joseph Signorile
Reference: https://github.com/RU-ECE/ECE451-Parallel/blob/main/sessions/07/00cleaned_ray
Cite: ChatGPT for syntax, debugging help, .ppm image output workaround, some CUDA help, and info
on how to run properly using Colab.
GitHub: https://github.com/Quarwar/RUParallelProgramming451

Description:
The host reads the configuration and builds the scene, then copies sphere and material data to
the GPU. A CUDA kernel assigns one thread to each pixel, traces its samples and bounces, and
writes packed pixel colors. The host copies the completed frame back and writes a PPM image.
Multi-frame renders are also sent to ffmpeg to create an MP4. Scene setup and output remain on
the CPU.

Build and run from this directory, with the CUDA Toolkit installed and an NVIDIA GPU available:
  nvcc -x cu -std=c++17 main.cpp -o main
  ./main testfast.conf

The config filename controls the output basename. Single-frame renders write PPM; convert one
to PNG with `ffmpeg -i fast.ppm fast.png`. Multi-frame renders also require ffmpeg to be
installed.

Run in Google Colab:
1. In Runtime > Change runtime type, select a GPU runtime, then reconnect if prompted.
2. In a code cell, clone the repository and enter this directory:
     !git clone https://github.com/Quarwar/RUParallelProgramming451.git
     %cd /content/RUParallelProgramming451/RayTracingCuda
3. Check that the runtime has an NVIDIA GPU and CUDA compiler:
     !nvidia-smi
     !nvcc --version
4. Compile and render the sample config:
     !nvcc -std=c++17 main.cu -o main
     !./main testfast.conf
5. To display the PPM output, convert it and show the PNG:
     !ffmpeg -y -i fast.ppm fast.png
     from IPython.display import Image, display
     display(Image(filename="fast.png"))

Colab must provide a GPU runtime with nvcc available. Install ffmpeg if it is missing; it is
needed for PNG conversion and for MP4 output from multi-frame configurations.

Benchmark (using testfast.conf; the OpenMP version is also in this file):
Optimized OpenMP: 4.32 second
GPU (CUDA):
*/

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <cuda_runtime.h>

const double infinity = std::numeric_limits<double>::infinity();
const double pi = 3.1415926535897932385;

using std::make_shared;
using std::shared_ptr;
using std::string;

// Give each OpenMP thread its own generator instead of sharing rand() state.
// This is crucial step for thread safety, ensuring that each thread doesn't access the
// same rng object.
inline std::mt19937& thread_rng() {
    thread_local std::mt19937 rng([] {
        std::random_device seed;
        return std::mt19937(seed());
    }());
    return rng;
}

inline double random_double() {
    return std::uniform_real_distribution<double>(0.0, 1.0)(thread_rng());
}

inline double random_double(double min, double max) {
    return min + (max - min) * random_double();
}

inline double degrees_to_radians(double degrees) {
    return degrees * (pi / 180.0);
}

#include "color.h"
#include "ray.h"
#include "hittable.h"
#include "hittable_list.h"
#include "material.h"
#include "sphere.h"

using namespace std;

struct GVec { double x, y, z; };
struct GSphere { GVec c, albedo; double radius, parameter; int type; };
__host__ __device__ GVec gv(double x,double y,double z){ return {x,y,z}; }
__host__ __device__ GVec operator+(GVec a,GVec b){return gv(a.x+b.x,a.y+b.y,a.z+b.z);}
__host__ __device__ GVec operator-(GVec a,GVec b){return gv(a.x-b.x,a.y-b.y,a.z-b.z);}
__host__ __device__ GVec operator-(GVec a){return gv(-a.x,-a.y,-a.z);}
__host__ __device__ GVec operator*(GVec a,double t){return gv(a.x*t,a.y*t,a.z*t);}
__host__ __device__ GVec operator*(double t,GVec a){return a*t;}
__host__ __device__ GVec operator/(GVec a,double t){return a*(1/t);}
__host__ __device__ GVec hadamard(GVec a,GVec b){return gv(a.x*b.x,a.y*b.y,a.z*b.z);}
__host__ __device__ double gd(GVec a,GVec b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__host__ __device__ GVec gcross(GVec a,GVec b){return gv(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);}
__host__ __device__ double glen(GVec a){return sqrt(gd(a,a));}
__host__ __device__ GVec gunit(GVec a){return a/glen(a);}
__device__ unsigned rng_next(unsigned long long& s){s^=s>>12;s^=s<<25;s^=s>>27;return (unsigned)((s*2685821657736338717ULL)>>32);}
__device__ double rnd(unsigned long long& s){return (rng_next(s)+0.5)/4294967296.0;}
__device__ GVec random_sphere(unsigned long long& s){for(;;){GVec p=gv(2*rnd(s)-1,2*rnd(s)-1,2*rnd(s)-1);double q=gd(p,p);if(q>1e-160&&q<=1)return p/sqrt(q);}}
__device__ GVec random_disk(unsigned long long& s){for(;;){GVec p=gv(2*rnd(s)-1,2*rnd(s)-1,0);if(gd(p,p)<1)return p;}}
__device__ bool sphere_hit(GVec o,GVec d,const GSphere& s,double tmin,double tmax,double& t,GVec& p,GVec& n,bool& front){
 GVec oc=s.c-o; double a=gd(d,d),h=gd(d,oc),c=gd(oc,oc)-s.radius*s.radius,disc=h*h-a*c; if(disc<0)return false;
 double root=(h-sqrt(disc))/a;if(root<=tmin||root>=tmax){root=(h+sqrt(disc))/a;if(root<=tmin||root>=tmax)return false;}
 t=root;p=o+d*t;GVec outward=(p-s.c)/s.radius;front=gd(d,outward)<0;n=front?outward:-outward;return true;
}
__device__ bool world_hit(GVec o,GVec d,const GSphere* spheres,int count,double& best,GVec& p,GVec& n,bool& front,int& idx){
 bool hit=false;best=1e300;for(int i=0;i<count;i++){double t;GVec hp,hn;bool hf;if(sphere_hit(o,d,spheres[i],0.001,best,t,hp,hn,hf)){hit=true;best=t;p=hp;n=hn;front=hf;idx=i;}}return hit;
}
__device__ GVec trace(GVec o,GVec d,const GSphere* spheres,int count,int depth,unsigned long long& state){
 GVec attenuation=gv(1,1,1);
 for(int bounce=0;bounce<depth;bounce++){
  double t;GVec p,n;bool front;int idx;
  if(!world_hit(o,d,spheres,count,t,p,n,front,idx)){GVec u=gunit(d);double a=.5*(u.y+1);return hadamard(attenuation,(1-a)*gv(1,1,1)+a*gv(.5,.7,1));}
  GSphere s=spheres[idx]; GVec scattered; bool valid=true;
  if(s.type==material::LAMBERTIAN){scattered=n+random_sphere(state);if(fabs(scattered.x)<1e-8&&fabs(scattered.y)<1e-8&&fabs(scattered.z)<1e-8)scattered=n;}
  else if(s.type==material::METAL){GVec u=gunit(d);scattered=(u-2*gd(u,n)*n)+s.parameter*random_sphere(state);valid=gd(scattered,n)>0;}
  else {double ri=front?1.0/s.parameter:s.parameter;GVec u=gunit(d);double ct=fmin(gd(-u,n),1.0),st=sqrt(1-ct*ct);bool reflect=ri*st>1;double r0=(1-ri)/(1+ri);r0*=r0;double reflectance=r0+(1-r0)*pow(1-ct,5);if(reflectance>rnd(state))reflect=true;if(reflect)scattered=u-2*gd(u,n)*n;else {GVec perp=ri*(u+ct*n);scattered=perp-sqrt(fabs(1-gd(perp,perp)))*n;}}
  if(!valid)return gv(0,0,0);attenuation=hadamard(attenuation,s.albedo);o=p;d=scattered;
 }
 return gv(0,0,0);
}
__global__ void render_kernel(uint32_t* pixels,const GSphere* spheres,int count,int width,int height,int spp,int depth,
 GVec center,GVec pixel00,GVec du,GVec dv,double scale,double defocus,GVec disk_u,GVec disk_v,unsigned long long seed){
 int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;if(x>=width||y>=height)return;
 unsigned long long state=seed^(0x9e3779b97f4a7c15ULL*(unsigned long long)(y*width+x+1));if(!state)state=1;
 GVec sum=gv(0,0,0);
 for(int k=0;k<spp;k++){GVec offset=gv(rnd(state)-.5,rnd(state)-.5,0);GVec target=pixel00+(x+offset.x)*du+(y+offset.y)*dv;GVec origin=center;if(defocus>0){GVec q=random_disk(state);origin=center+q.x*disk_u+q.y*disk_v;}sum=sum+trace(origin,target-origin,spheres,count,depth,state);}
 GVec c=sum*scale;double r=sqrt(c.x>0?c.x:0),g=sqrt(c.y>0?c.y:0),b=sqrt(c.z>0?c.z:0);
 int rb=(int)(256*(r<.999?r:.999)),gb=(int)(256*(g<.999?g:.999)),bb=(int)(256*(b<.999?b:.999));pixels[y*width+x]=0xFF000000|(bb<<16)|(gb<<8)|rb;
}

string read_config(ifstream& conf, const string& key, string default_value) {
    string line;
    getline(conf, line);
    stringstream ss(line);
    string confkey, value;
    ss >> confkey >> value;
    if (key != confkey)
        cerr << "Key " << key << " not found in config file\n";
    return (key == confkey) ? value : default_value;
}

int read_config(ifstream& conf, const string& key, int default_value) {
    string line;
    getline(conf, line);
    stringstream ss(line);
    string confkey, value;
    ss >> confkey >> value;
    if (key != confkey)
        cerr << "Key " << key << " not found in config file\n";
    return (key == confkey) ? stoi(value) : default_value;
}

double read_config(ifstream& conf, const string& key, double default_value) {
    string line;
    getline(conf, line);
    stringstream ss(line);
    string confkey, value;
    ss >> confkey >> value;
    if (key != confkey)
        cerr << "Key " << key << " not found in config file\n";
    return (key == confkey) ? stod(value) : default_value;
}

vec3 read_config(ifstream& conf, const string& key, vec3 default_value) {
    string line;
    getline(conf, line);
    stringstream ss(line);
    string confkey;
    double x, y, z;
    ss >> confkey;
    if (key != confkey) {
        cerr << "Key " << key << " not found in config file\n";
        return default_value;
    }
    if (ss >> x >> y >> z)
        return vec3(x, y, z);
    cerr << "Could not read 3 values for " << key << "\n";
    return default_value;
}

void build_simple_world(hittable_list& world) {
    auto ground_material = make_shared<lambertian>(color(0.2, 0.2, 0.5));
    world.add(make_shared<sphere>(point3(0, -1000, 0), 1000, ground_material));
    auto material1 = make_shared<dielectric>(1.5);
    world.add(make_shared<sphere>(point3(0, 1, 0), 1.0, material1));

    auto material2 = make_shared<lambertian>(color(0.4, 0.2, 0.1));
    world.add(make_shared<sphere>(point3(-1, 1, -3), 1.0, material2));

    auto material3 = make_shared<metal>(color(0.7, 0.6, 0.5), 0.0);
    world.add(make_shared<sphere>(point3(3, 1.5, 2.5), 1.5, material3));

    auto red = color(0.65, 0.05, 0.05);
    auto albedo = red * red;
    auto sphere_material = make_shared<lambertian>(albedo);
    world.add(make_shared<sphere>(point3(4.5, 0.3, 1.0), 0.6, sphere_material));

    cout << "Built world: " << world.objects.size() << " objects\n";
}

void build_world(hittable_list& world, int min_coord, int max_coord) {
    auto ground_material = make_shared<lambertian>(color(0.5, 0.5, 0.5));
    world.add(make_shared<sphere>(point3(0, -1000, 0), 1000, ground_material));

    for (int a = min_coord; a < max_coord; a++) {
        for (int b = min_coord; b < max_coord; b++) {
            auto choose_mat = random_double();
            point3 center(a + 0.9 * random_double(), 0.2, b + 0.9 * random_double());

            if ((center - point3(4, 0.2, 0)).length() > 0.9) {
                shared_ptr<material> sphere_material;
                if (choose_mat < 0.8) {
                    auto albedo = color::random() * color::random();
                    sphere_material = make_shared<lambertian>(albedo);
                    world.add(make_shared<sphere>(center, 0.2, sphere_material));
                } else if (choose_mat < 0.95) {
                    auto albedo = color::random(0.5, 1);
                    auto fuzz = random_double(0, 0.5);
                    sphere_material = make_shared<metal>(albedo, fuzz);
                    world.add(make_shared<sphere>(center, 0.2, sphere_material));
                } else {
                    sphere_material = make_shared<dielectric>(1.5);
                    world.add(make_shared<sphere>(center, 0.2, sphere_material));
                }
            }
        }
    }

    world.add(make_shared<sphere>(point3(0, 1, 0), 1.0, make_shared<dielectric>(1.5)));
    world.add(make_shared<sphere>(point3(-4, 1, 0), 1.0,
                                  make_shared<lambertian>(color(0.4, 0.2, 0.1))));
    world.add(make_shared<sphere>(point3(4, 1, 0), 1.0,
                                  make_shared<metal>(color(0.7, 0.6, 0.5), 0.0)));
    cout << "Built world: " << world.objects.size() << " objects\n";
}

class parallel_camera {
  public:
    double aspect_ratio = 1.0;
    int image_width = 100;
    int image_height = 100;
    int samples_per_pixel = 10;
    int max_depth = 10;
    double vfov = 90;
    point3 lookfrom = point3(0, 0, 0);
    point3 lookat = point3(0, 0, -1);
    vec3 vup = vec3(0, 1, 0);
    double defocus_angle = 0;
    double focus_dist = 10;

    void render(const hittable& world, uint32_t* pixels) {
        initialize();
        vector<GSphere> host_spheres;
        const auto& objects = static_cast<const hittable_list&>(world).objects;
        host_spheres.reserve(objects.size());
        for (const auto& object : objects) {
            auto s = dynamic_pointer_cast<sphere>(object);
            if (!s) throw runtime_error("CUDA renderer supports sphere objects only");
            const auto& m = s->gpu_material();
            color a = m->gpu_albedo();
            host_spheres.push_back({{s->gpu_center().x(),s->gpu_center().y(),s->gpu_center().z()},
                                    {a.x(),a.y(),a.z()},s->gpu_radius(),m->gpu_parameter(),m->type()});
        }
        GSphere* device_spheres=nullptr; uint32_t* device_pixels=nullptr;
        auto check=[](cudaError_t e,const char* operation){if(e!=cudaSuccess)throw runtime_error(string(operation)+": "+cudaGetErrorString(e));};
        check(cudaMalloc(&device_spheres,host_spheres.size()*sizeof(GSphere)),"cudaMalloc spheres");
        check(cudaMalloc(&device_pixels,(size_t)image_width*image_height*sizeof(uint32_t)),"cudaMalloc pixels");
        check(cudaMemcpy(device_spheres,host_spheres.data(),host_spheres.size()*sizeof(GSphere),cudaMemcpyHostToDevice),"copy spheres");
        dim3 block(16,16), grid((image_width+15)/16,(image_height+15)/16);
        render_kernel<<<grid,block>>>(device_pixels,device_spheres,(int)host_spheres.size(),image_width,image_height,
            samples_per_pixel,max_depth,gv(center.x(),center.y(),center.z()),
            gv(pixel00_loc.x(),pixel00_loc.y(),pixel00_loc.z()),
            gv(pixel_delta_u.x(),pixel_delta_u.y(),pixel_delta_u.z()),
            gv(pixel_delta_v.x(),pixel_delta_v.y(),pixel_delta_v.z()),pixel_samples_scale,defocus_angle,
            gv(defocus_disk_u.x(),defocus_disk_u.y(),defocus_disk_u.z()),
            gv(defocus_disk_v.x(),defocus_disk_v.y(),defocus_disk_v.z()),
            (unsigned long long)std::random_device{}());
        check(cudaGetLastError(),"launch render kernel");
        check(cudaMemcpy(pixels,device_pixels,(size_t)image_width*image_height*sizeof(uint32_t),cudaMemcpyDeviceToHost),"copy pixels");
        cudaFree(device_pixels); cudaFree(device_spheres);
    }

  private:
    double pixel_samples_scale;
    point3 center;
    point3 pixel00_loc;
    vec3 pixel_delta_u;
    vec3 pixel_delta_v;
    vec3 u, v, w;
    vec3 defocus_disk_u;
    vec3 defocus_disk_v;

    uint32_t conv_color(const color& pixel_color) const {
        auto r = linear_to_gamma(pixel_color.x());
        auto g = linear_to_gamma(pixel_color.y());
        auto b = linear_to_gamma(pixel_color.z());
        static const interval intensity(0.000, 0.999);
        int rbyte = int(256 * intensity.clamp(r));
        int gbyte = int(256 * intensity.clamp(g));
        int bbyte = int(256 * intensity.clamp(b));
        return 0xFF000000 | (bbyte << 16) | (gbyte << 8) | rbyte;
    }

    void initialize() {
        pixel_samples_scale = 1.0 / samples_per_pixel;
        center = lookfrom;
        auto theta = degrees_to_radians(vfov);
        auto h = std::tan(theta / 2);
        auto viewport_height = 2 * h * focus_dist;
        auto viewport_width = viewport_height * (double(image_width) / image_height);
        w = unit_vector(lookfrom - lookat);
        u = unit_vector(cross(vup, w));
        v = cross(w, u);
        vec3 viewport_u = viewport_width * u;
        vec3 viewport_v = viewport_height * -v;
        pixel_delta_u = viewport_u / image_width;
        pixel_delta_v = viewport_v / image_height;
        auto viewport_upper_left = center - (focus_dist * w) - viewport_u / 2 - viewport_v / 2;
        pixel00_loc = viewport_upper_left + 0.5 * (pixel_delta_u + pixel_delta_v);
        auto defocus_radius = focus_dist * std::tan(degrees_to_radians(defocus_angle / 2));
        defocus_disk_u = u * defocus_radius;
        defocus_disk_v = v * defocus_radius;
    }

    ray get_ray(int i, int j) const {
        auto offset = vec3(random_double() - 0.5, random_double() - 0.5, 0);
        auto pixel_sample = pixel00_loc
                          + ((i + offset.x()) * pixel_delta_u)
                          + ((j + offset.y()) * pixel_delta_v);
        auto ray_origin = (defocus_angle <= 0) ? center : defocus_disk_sample();
        return ray(ray_origin, pixel_sample - ray_origin);
    }

    point3 defocus_disk_sample() const {
        auto p = random_in_unit_disk();
        return center + (p[0] * defocus_disk_u) + (p[1] * defocus_disk_v);
    }

    color ray_color(const ray& r, int depth, const hittable& world) const {
        if (depth <= 0)
            return color(0, 0, 0);
        hit_record rec;
        if (world.hit(r, interval(0.001, infinity), rec)) {
            ray scattered;
            color attenuation;
            if (rec.mat->scatter(r, rec, attenuation, scattered))
                return attenuation * ray_color(scattered, depth - 1, world);
            return color(0, 0, 0);
        }
        vec3 unit_direction = unit_vector(r.direction());
        auto a = 0.5 * (unit_direction.y() + 1.0);
        return (1.0 - a) * color(1.0, 1.0, 1.0) + a * color(0.5, 0.7, 1.0);
    }
};

FILE* setup_video_pipe(int width, int height, int fps, const char* filename) {
    char command[512];
    snprintf(command, sizeof(command),
             "ffmpeg -y -f rawvideo -pix_fmt rgba -s %dx%d -r %d -i - "
             "-c:v libx264 -preset fast -crf 22 -pix_fmt yuv420p %s",
             width, height, fps, filename);
    return popen(command, "w");
}

void write_frame(FILE* pipe, const uint8_t* rgba_data, size_t frame_size) {
    fwrite(rgba_data, 1, frame_size, pipe);
    fflush(pipe);
}

// PPM output avoids the WebP development-library dependency of the original writer (credit: ChatGPT).
void write_ppm(const string& filename, uint32_t* pixels, int width, int height) {
    ofstream output(filename, ios::binary);
    output << "P6\n" << width << ' ' << height << "\n255\n";
    for (int i = 0; i < width * height; i++) {
        output.put(static_cast<char>(pixels[i] & 0xFF));
        output.put(static_cast<char>((pixels[i] >> 8) & 0xFF));
        output.put(static_cast<char>((pixels[i] >> 16) & 0xFF));
    }
}

void render(const char conffile[]) {
    ifstream conf(conffile);
    string filename = read_config(conf, "filename", "test");
    uint32_t w = read_config(conf, "w", 1200);
    uint32_t h = read_config(conf, "h", 1024);
    uint32_t num_frames = read_config(conf, "num_frames", 1);
    uint32_t worldid = read_config(conf, "world", 0);
    int min_coord = read_config(conf, "min_coord", -11);
    int max_coord = read_config(conf, "max_coord", 11);
    int samples_per_pixel = read_config(conf, "samples_per_pixel", 10);
    int max_depth = read_config(conf, "max_depth", 20);
    double vfov = read_config(conf, "vfov", 20.0);
    double defocus_angle = read_config(conf, "defocus_angle", 0.1);
    double focus_dist = read_config(conf, "focus_dist", 10.0);
    vec3 lookfrom0 = read_config(conf, "lookfrom0", vec3(13, 2, 3));
    vec3 lookat0 = read_config(conf, "lookat0", vec3(0, 0, 0));
    vec3 vup0 = read_config(conf, "vup0", vec3(0, 1, 0));
    vec3 lookfrom1 = read_config(conf, "lookfrom1", vec3(13, 2, 3));
    vec3 lookat1 = read_config(conf, "lookat1", vec3(0, 0, 0));
    vec3 vup1 = read_config(conf, "vup1", vec3(0, 1, 0));

    hittable_list world;
    if (worldid == 0)
        build_simple_world(world);
    else if (worldid == 1)
        build_world(world, min_coord, max_coord);
    else {
        cerr << "Invalid world number\n";
        return;
    }

    parallel_camera cam;
    cam.aspect_ratio = 16.0 / 9.0;
    cam.image_width = w;
    cam.image_height = h;
    cam.samples_per_pixel = samples_per_pixel;
    cam.max_depth = max_depth;
    cam.vfov = vfov;
    cam.lookfrom = lookfrom0;
    cam.lookat = lookat0;
    cam.vup = vup0;
    cam.defocus_angle = defocus_angle;
    cam.focus_dist = focus_dist;

    cout << left
         << setw(20) << "filename:" << filename << '\n'
         << setw(20) << "w:" << w << '\n'
         << setw(20) << "h:" << h << '\n'
         << setw(20) << "world:" << worldid << '\n'
         << setw(20) << "samples_per_pixel:" << samples_per_pixel << '\n'
         << setw(20) << "max_depth:" << max_depth << '\n';

    const float per_frame = 1.0 / num_frames;
    const vec3 delta_lookfrom = lookfrom1 - lookfrom0;
    const vec3 delta_lookat = lookat1 - lookat0;
    const vec3 delta_vup = vup1 - vup0;
    constexpr int fps = 30;
    string video_filename = filename + ".mp4";
    FILE* video_pipe = num_frames > 1
        ? setup_video_pipe(cam.image_width, cam.image_height, fps, video_filename.c_str())
        : nullptr;
    const size_t frame_size = static_cast<size_t>(cam.image_width) * cam.image_height * 4;
    uint32_t* rgba_buffer = new uint32_t[cam.image_width * cam.image_height];
    for (uint32_t frame = 0; frame < num_frames; frame++) {
        float f = frame * per_frame;
        cam.lookfrom = lookfrom0 + f * delta_lookfrom;
        cam.lookat = lookat0 + f * delta_lookat;
        cam.vup = vup0 + f * delta_vup;
        cam.render(world, rgba_buffer);
        if (frame == 0) {
            string image_filename = filename;
            size_t extension = image_filename.rfind('.');
            if (extension == string::npos)
                image_filename += ".ppm";
            else
                image_filename.replace(extension, string::npos, ".ppm");
            write_ppm(image_filename, rgba_buffer, cam.image_width, cam.image_height);
        }
        if (num_frames > 1)
            write_frame(video_pipe, reinterpret_cast<uint8_t*>(rgba_buffer), frame_size);
    }
    if (num_frames > 1)
        pclose(video_pipe);
    delete[] rgba_buffer;
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        render("raytrace.conf");
        return 0;
    }
    for (int i = 1; i < argc; i++)
        render(argv[i]);
    return 0;
}

#include "runtime.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace ds {
namespace {
constexpr int patch=14, scale=3, token=129264, budget=1024;
int sizeOf(const Json& field) {
    double n=field.number_value();
    if(!field.is_number() || !(n>=1 && n<=8192) || n!=std::floor(n))
        throw std::invalid_argument("invalid RGB image dimensions");
    return int(n);
}
int nibble(unsigned char c) {
    if(c>='0' && c<='9')return c-'0';
    if(c>='a' && c<='f')return c-'a'+10;
    if(c>='A' && c<='F')return c-'A'+10;
    throw std::invalid_argument("invalid RGB hex");
}
int tokens(int h,int w){return ((h+scale-1)/scale)*((w+scale-1)/scale+1)+2;}
float bf16(float x) {
    uint32_t v;
    std::memcpy(&v,&x,4);
    v=(v+0x7fffu+((v>>16)&1)) & 0xffff0000u;
    std::memcpy(&x,&v,4);
    return x;
}
// 1214: centre the unrotated RGB image, preserve aspect ratio and pad
// channels with 127. Emit row-major patch tokens with planar RGB inside.
Image patches(const Json &im) {
    const int w=sizeOf(im["width"]), h=sizeOf(im["height"]);
    const auto &s=im["rgb_hex"].string_value();
    if(s.size()!=size_t(w)*h*6 || std::max(w,h)>32*std::min(w,h))
        throw std::invalid_argument("requires RGB8 hex and aspect ratio <= 32");
    std::vector<unsigned char> rgb(s.size()/2);
    for(size_t i=0;i<rgb.size();i++)rgb[i]=(nibble(s[i*2])<<4)|nibble(s[i*2+1]);
    double zoom=std::max(1.,544./std::sqrt(double(w*h)));
    int bh=std::max(1,int(h*zoom)), bw=std::max(1,int(w*zoom));
    int nh=(bh+patch-1)/patch, nw=(bw+patch-1)/patch;
    if(tokens(nh,nw)>budget) {
        double r=double(bh)/bw, mx=std::sqrt((budget-2)/r+.25)-.5;
        double f=std::min(std::floor(mx)*scale/bw,std::floor(mx*r)*scale/bh);
        nh=int(bh*f);nw=int(bw*f);
    }
    if(nh<=0||nw<=0||tokens(nh,nw)>budget)throw std::invalid_argument("unsupported image grid");
    const int W=nw*patch,H=nh*patch;
    const double ratio=std::min(double(W)/w,double(H)/h);
    int rw=std::max(1,int(std::nearbyint(w*ratio))),rh=std::max(1,int(std::nearbyint(h*ratio)));
    int x0=int(std::nearbyint((W-rw)*.5)),y0=int(std::nearbyint((H-rh)*.5));
    Image image{nh,nw,{}};
    image.data.resize(size_t(W)*H*3);
    for(int y=0;y<H;y++) for(int x=0;x<W;x++) {
        int dx=x-x0,dy=y-y0;
        double u=std::clamp((dx+.5)*w/rw-.5,0.,double(w-1));
        double v=std::clamp((dy+.5)*h/rh-.5,0.,double(h-1));
        int ix=int(u),iy=int(v);
        u-=ix; v-=iy;
        for(int c=0;c<3;c++){
            auto row=[&](int ry){
                const auto* a=&rgb[(ry*w+ix)*3+c];
                return (1-u)*a[0]+u*a[ix+1<w?3:0];
            };
            int value=127;
            if(dx>=0 && dx<rw && dy>=0 && dy<rh)
                value=int(std::round((1-v)*row(iy)+v*row(std::min(h-1,iy+1))));
            size_t pos=(((y/patch*nw+x/patch)*3+c)*patch+y%patch)*patch+x%patch;
            image.data[pos]=bf16((float(value)/255.f-.5f)*2.f);
        }
    }
    return image;
}
}
void expandImages(Request& q,const Json& images) {
    if(!images.is_array()||images.array_items().empty()||images.array_items().size()>8)
        throw std::invalid_argument("expected one to eight images");
    size_t n=std::count(q.ids.begin(),q.ids.end(),token);
    if(n && n!=images.array_items().size())throw std::invalid_argument("image token count mismatch");
    if(!n){
        auto it=std::find(q.ids.begin(),q.ids.end(),128803); // user
        if(it==q.ids.end()) throw std::invalid_argument("raw inputs require image placeholders");
        q.ids.insert(it+1,images.array_items().size(),token);
    }
    Ids out;
    for(int id:q.ids) {
        if(id!=token){out.push_back(id); continue;}
        Image im=patches(images.array_items()[q.images.size()]);
        q.grid.insert(q.grid.end(),{int(out.size()),im.h,im.w});
        out.insert(out.end(),tokens(im.h,im.w),token);
        q.images.push_back(std::move(im));
    }
    q.ids.swap(out);
}
int launchImageRequest(fastllm::basellm &model,const Request& q) {
    using namespace fastllm;
    std::vector<std::unique_ptr<Data>> owner;
    std::map<std::string,std::vector<Data*>> inputs;
    for(const auto& im:q.images) {
        owner.emplace_back(new Data(FLOAT32,{im.h*im.w,3*patch*patch},im.data));
        inputs["pixel_values"].push_back(owner.back().get());
    }
    owner.emplace_back(new Data(INT32,{int(q.images.size()),3}));
    owner.back()->Allocate();
    std::memcpy(owner.back()->cpuData,q.grid.data(),q.grid.size()*sizeof(int));
    inputs["image_grid"].push_back(owner.back().get());
    // Do not give the prefix cache a text-only identity for a media request.
    int h=model.LaunchResponseTokens(q.ids,q.gen,inputs);
    if(h>=0)for(auto& data:owner)data.release(); // ResponseContext now owns these
    return h;
}
}

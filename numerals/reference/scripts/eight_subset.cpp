// Exact spatial exclusion for rational Riesz witnesses. Python provides outward
// integer enclosures and compares the surviving leaves as exact fractions.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#else
int omp_get_max_threads() { return 1; }
#endif

using I = std::int64_t;
using Wide = __int128_t;
using Count = __uint128_t;
#ifndef RIESZ_SITE_COUNT
#define RIESZ_SITE_COUNT 8
#endif
constexpr int K = RIESZ_SITE_COUNT;
constexpr I G = 1 << 14;
constexpr int dirs[8][2] = {{1,0},{0,1},{1,1},{-1,1},{2,1},{-1,2},{1,2},{-2,1}};
constexpr int lengths[4] = {1,2,5,5};
using State = std::array<int,K>;

struct Box {
    std::array<I,8> lo{}, hi{};
    I x=0, y=0, rx=0, ry=0, size2=0;
    int count=0, left=-1, right=-1, point=-1;
    std::array<Count,K+1> ways{};
};
struct Coeff { I basic=0, constant=0, gx=0, gy=0; };
struct CacheEntry { std::uint64_t key=0; Coeff value; };
struct Totals {
    Count excluded=0;
    std::uint64_t visited=0, pruned=0, leaves=0;
    std::vector<State> survivors;
};
std::vector<Box> points, nodes;
I ceiling_score, weight;
std::atomic<std::uint64_t> progress{0};

std::string decimal(Count n) {
    std::string s;
    do { s.push_back('0'+int(n%10)); n/=10; } while(n);
    std::reverse(s.begin(),s.end()); return s;
}
I sq(I x) { return x*x; }
void finish_box(Box& b) {
    b.x=(b.lo[0]+b.hi[0])/2; b.y=(b.lo[1]+b.hi[1])/2;
    b.rx=std::max(b.x-b.lo[0],b.hi[0]-b.x);
    b.ry=std::max(b.y-b.lo[1],b.hi[1]-b.y);
    b.size2=sq(b.hi[0]-b.lo[0])+sq(b.hi[1]-b.lo[1]);
    b.ways[0]=1;
    for(int n=1;n<=K && n<=b.count;++n) b.ways[n]=b.ways[n-1]*(b.count-n+1)/n;
}
int tree(std::vector<int>& order,int from,int to) {
    Box b=points[order[from]]; b.count=to-from;
    for(int pos=from+1;pos<to;++pos) {
        const Box& p=points[order[pos]];
        for(int d=0;d<8;++d) {
            b.lo[d]=std::min(b.lo[d],p.lo[d]); b.hi[d]=std::max(b.hi[d],p.hi[d]);
        }
    }
    finish_box(b);
    if(to-from==1) b.point=order[from];
    else {
        int d=(b.hi[0]-b.lo[0] >= b.hi[1]-b.lo[1]) ? 0:1;
        int mid=(from+to)/2;
        auto less=[d](int i,int j) {
            I a=points[i].lo[d]+points[i].hi[d], c=points[j].lo[d]+points[j].hi[d];
            return a==c ? i<j : a<c;
        };
        std::nth_element(order.begin()+from,order.begin()+mid,order.begin()+to,less);
        b.left=tree(order,from,mid); b.right=tree(order,mid,to); b.point=-1;
    }
    nodes.push_back(b);
    return int(nodes.size())-1;
}

// Every direction pair is an orthogonal frame. Take the tightest outward
// squared-diameter bound from the four frames.
I far_squared(const Box& a,const Box& b) {
    I result=std::numeric_limits<I>::max();
    for(int f=0;f<4;++f) {
        int i=2*f, j=i+1;
        I dx=std::max(a.hi[i]-b.lo[i],b.hi[i]-a.lo[i]);
        I dy=std::max(a.hi[j]-b.lo[j],b.hi[j]-a.lo[j]);
        I den=lengths[f];
        result=std::min(result,(sq(dx)+sq(dy)+den-1)/den);
    }
    return result;
}
Coeff coefficients(int first,int second) {
    const Box& a=nodes[first]; const Box& b=nodes[second];
    I distance=far_squared(a,b);
    I basic=distance ? std::min(ceiling_score+1,weight/distance) : ceiling_score+1;
    Coeff result{basic,basic*G,0,0};
    I dx=a.x-b.x, dy=a.y-b.y, q0=sq(dx)+sq(dy);
    I rx=a.rx+b.rx, ry=a.ry+b.ry, err2=sq(rx)+sq(ry);
    if(q0==0 || q0<2*err2) return result;
    I t=std::min(ceiling_score,weight/q0);
    Wide t2=Wide(t)*t;
    // W/q >= 2t-t^2 q/W. Expand q about the two box centers, bound
    // the quadratic remainder by err2 and retain the signed linear term.
    // Integer rounding of each gradient costs at most rx+ry in G units.
    result.constant=2*t*G-I((t2*(q0+err2)*G+weight-1)/weight)-rx-ry;
    auto gradient=[&](I d) -> I {
        Wide n=-2*t2*d*G;
        return n>=0 ? I(n/weight) : -I((-n+weight-1)/weight);
    };
    result.gx=gradient(dx); result.gy=gradient(dy);
    return result;
}
const Coeff& lookup(int a,int b,std::vector<CacheEntry>& cache) {
    const std::uint64_t key=(std::uint64_t(std::uint32_t(a)+1)<<32)|std::uint32_t(b+1);
    std::uint64_t h=key^(key>>29);
    h*=0x9e3779b185ebca87ULL; h^=h>>32;
    auto& entry=cache[h&(cache.size()-1)];
    if(entry.key!=key) {entry.key=key; entry.value=coefficients(a,b);}
    return entry.value;
}

// Minimum of a linear term over enclosing coordinate and diagonal strips.
I min_linear(const Box& b,I gx,I gy) {
    I ax=std::abs(gx), ay=std::abs(gy), m=std::min(ax,ay);
    I xpart=gx>=0 ? b.lo[0]-b.x : b.x-b.hi[0];
    I ypart=gy>=0 ? b.lo[1]-b.y : b.y-b.hi[1];
    I diagonal;
    if((gx>=0)==(gy>=0)) diagonal=gx>=0 ? b.lo[2]-b.x-b.y : b.x+b.y-b.hi[2];
    else diagonal=gy>=0 ? b.lo[3]+b.x-b.y : b.y-b.x-b.hi[3];
    return (ax-m)*xpart+(ay-m)*ypart+m*diagonal;
}
bool excludes(const State& state,std::vector<CacheEntry>& cache) {
    I basic=0, affine=0;
    I gx[K]={}, gy[K]={};
    for(int i=0;i<K;++i) for(int j=i+1;j<K;++j) {
        const auto& c=lookup(state[i],state[j],cache);
        basic+=c.basic;
        if(basic>ceiling_score) return true;
        affine+=c.constant;
        gx[i]+=c.gx; gx[j]-=c.gx; gy[i]+=c.gy; gy[j]-=c.gy;
    }
    for(int i=0;i<K;++i) affine+=min_linear(nodes[state[i]],gx[i],gy[i]);
    return affine>ceiling_score*G;
}
Count choices(const State& s) {
    Count count=1;
    for(int i=0;i<K;) {
        int j=i+1; while(j<K && s[j]==s[i]) ++j;
        count*=nodes[s[i]].ways[j-i]; i=j;
    }
    return count;
}
int split_index(const State& s) {
    int chosen=-1;
    for(int i=0;i<K;++i)
        if(nodes[s[i]].count>1 && (chosen<0 || nodes[s[i]].size2>nodes[s[chosen]].size2))
            chosen=i;
    return chosen;
}
template<class F> void children(const State& s,int at,F visit) {
    const auto& n=nodes[s[at]]; int end=at+1;
    while(end<K && s[end]==s[at]) ++end;
    int m=end-at;
    for(int i=std::max(0,m-nodes[n.right].count);i<=std::min(m,nodes[n.left].count);++i) {
        State next=s;
        std::fill(next.begin()+at,next.begin()+at+i,n.left);
        std::fill(next.begin()+at+i,next.begin()+end,n.right);
        visit(next);
    }
}
void search(const State& s,std::vector<CacheEntry>& cache,Totals& stats) {
    ++stats.visited;
    if((stats.visited & ((1<<20)-1))==0) progress.fetch_add(1<<20,std::memory_order_relaxed);
    if(excludes(s,cache)) {
        ++stats.pruned; stats.excluded+=choices(s);
        return;
    }
    int at=split_index(s);
    if(at<0) {
        State ids; for(int i=0;i<K;++i) ids[i]=nodes[s[i]].point;
        std::sort(ids.begin(),ids.end()); stats.survivors.push_back(ids); ++stats.leaves;
        return;
    }
    children(s,at,[&](const auto& child){search(child,cache,stats);});
}
int main(int argc,char** argv) {
    if(argc!=3) {std::cerr<<"usage: eight_subset input output\n"; return 2;}
    std::ifstream input(argv[1]); int n,k;
    if(!(input>>n>>k>>ceiling_score>>weight) || k!=K || n<K || ceiling_score>500000000
       || weight!=(I(1)<<60)) throw std::runtime_error("unexpected search bounds");
    // Ten-site certificates use this backend on contracted grids. This bound
    // keeps every binomial coefficient and subtotal in an unsigned 128-bit word.
    if(K==10 && n>12000) throw std::runtime_error("ten-site subset count exceeds the supported grid size");
    for(int i=0;i<n;++i) {
        I xl,xu,yl,yu; if(!(input>>xl>>xu>>yl>>yu) || xl<0 || yl<0 || xu>2000000 || yu>2000000
            || xl>xu || yl>yu || (K==8 && (xu-xl>1 || yu-yl>1)))
            throw std::runtime_error("invalid outward box");
        Box p;
        for(int d=0;d<8;++d) {
            I a=dirs[d][0], b=dirs[d][1];
            p.lo[d]=a*(a>=0?xl:xu)+b*(b>=0?yl:yu);
            p.hi[d]=a*(a>=0?xu:xl)+b*(b>=0?yu:yl);
        }
        points.push_back(p);
    }
    std::vector<int> order(n); std::iota(order.begin(),order.end(),0);
    nodes.reserve(2*n); int root=tree(order,0,n);
    State all; all.fill(root);
    std::vector<State> tasks{all};
    std::uint64_t before=0;
    while(tasks.size()<1536) {
        std::vector<State> next;
        for(const State& s:tasks) {
            int at=split_index(s);
            if(at<0) next.push_back(s);
            else {++before; children(s,at,[&](const auto& t){next.push_back(t);});}
        }
        if(next.size()==tasks.size()) break;
        tasks.swap(next);
    }
    Totals total; total.visited=before;
    int done=0;
    std::cerr<<"search tasks "<<tasks.size()<<", threads "<<omp_get_max_threads()<<"\n";
    #pragma omp parallel
    {
        std::vector<CacheEntry> cache(1<<17);
        Totals local;
        #pragma omp for schedule(dynamic,1)
        for(std::size_t i=0;i<tasks.size();++i) {
            search(tasks[i],cache,local);
            #pragma omp critical(progress_update)
            { ++done; if(done % 256==0) std::cerr<<"completed "<<done<<"/"<<tasks.size()
                <<", visited at least "<<progress.load()<<"\n"; }
        }
        #pragma omp critical(merge)
        {
            total.excluded+=local.excluded; total.visited+=local.visited; total.pruned+=local.pruned;
            total.leaves+=local.leaves;
            total.survivors.insert(total.survivors.end(),local.survivors.begin(),local.survivors.end());
        }
    }
    if(total.excluded+total.leaves!=nodes[root].ways[K]) throw std::runtime_error("subset accounting failed");
    std::sort(total.survivors.begin(),total.survivors.end());
    std::ofstream result(argv[2]);
    result<<total.visited<<" "<<total.pruned<<" "<<decimal(total.excluded)<<" "<<total.leaves<<"\n";
    for(const auto& ids:total.survivors) {for(int id:ids) result<<id<<" "; result<<"\n";}
    std::cerr<<"covered "<<decimal(total.excluded+total.leaves)<<" subsets, "<<total.leaves<<" exact finalists\n";
}

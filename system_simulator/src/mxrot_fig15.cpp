#include "serial_ddr_clock.hpp"
#include "rank_row_policy.hpp"
#include <fstream>
// Numerical-free translation of the accepted Python edge scheduler.
// No observed cycle totals or RTL traces are used by the predictor.
#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
using U=uint64_t;
struct FIFO {
 int chunks,state=0,chunk=0; U cap,count=0,high=0; bool valid=false;
 FIFO(int c,U capacity):chunks(c),cap(capacity){}
 bool ready()const{return state==0 && count<cap;}
 bool idle()const{return count==0 && !valid && state==0;}
 void tick(bool input,bool accept){int s=state;bool v=valid;
  if(v&&accept)valid=false;
  if(s==0){chunk=0;if(input&&ready())state=1;else if(count&&!v)state=2;}
  else if(s==1){if(chunk==chunks-1){++count;high=std::max(high,count);state=0;}else ++chunk;}
  else if(s==2)state=3;
  else if(s==3){if(chunk==chunks-1){--count;valid=true;state=0;}else{++chunk;state=2;}}
 }
};
struct Signals {bool cmd,raw,weight,meta,c0,out;};
struct Input {bool cmd;int rows;bool first,last,cached,c0,raw,weight,meta,seed,outready;};
struct Core {
 int mode,state=0,rows=32,raw=0,q=0,w=0,m=0,seed=0,read=0,word=0;
 bool cached=false,bcached=false,c0=false,last=true,done=false;
 U array_end=0;std::deque<U> quant;
 // total/load/fetch/array/output/output_stall, current segment only.
 std::array<U,6> counters{};
 explicit Core(int f):mode(f){}
 Signals outputs()const{return {state==0,state==1&&!cached&&raw<rows,state==1&&w<16,state==1&&m<32,state==1&&c0&&seed<2*rows,state==6};}
 void tick(U cycle,const Input& x){auto old=outputs();int s=state;done=false;
  if(s){++counters[0];if(s==1)++counters[1];if(s==3)++counters[2];if(s==5)++counters[3];if(s==6){++counters[4];if(!x.outready)++counters[5];}}
  int oq=q,ow=w,om=m,os=seed;
  if(x.cmd&&old.cmd){rows=x.rows;last=x.last;state=1;cached=x.cached;c0=x.c0&&x.first;seed=raw=q=w=m=read=word=0;
   if(cached)q=rows;counters.fill(0);
  }
  if(x.raw&&old.raw){++raw;quant.push_back(cycle+(mode==0?9:3));}
  if(!quant.empty()&&quant.front()==cycle){if(s==1)++q;quant.pop_front();}
  if(x.weight&&old.weight)++w;if(x.meta&&old.meta)++m;if(x.seed&&old.c0)++seed;
  if(s==1&&oq==rows&&ow==16&&om==32&&(!c0||os==2*rows))state=2;
  else if(s==2){state=(cached || bcached) ? 3 : 4;read=0;}
  // 32 pipelined SRAM issues followed by two registered return edges.
  else if(s==3){++read;if(read==(bcached ? 32 : rows)+2)state=4;}
  else if(s==4){state=5;array_end=cycle+34;}
  else if(s==5&&cycle==array_end){if(last)state=6;else{state=0;done=true;}}
  else if(s==6&&x.outready){if(word==rows*2-1){state=0;done=true;}else ++word;}
 }
};
int main(int argc,char**argv){try{
 if(argc<13||argc>14)throw std::runtime_error("M N K mode C0 latency stalls command_cycle max_cycles record required");
 U M=std::stoull(argv[1]),N=std::stoull(argv[2]),K=std::stoull(argv[3]);
 int mode=std::stoi(argv[4]);bool c0=std::stoi(argv[5]);U latency=std::stoull(argv[6]);bool stalls=std::stoi(argv[7]);
 U command=std::stoull(argv[8]),maxcycles=std::stoull(argv[9]);bool record=std::stoi(argv[10]);bool partial=std::stoi(argv[11]);
 if(!M||!N||!K||M>UINT32_MAX||N>UINT32_MAX||K>UINT32_MAX||N%32||K%32||mode<0||mode>2)throw std::runtime_error("shape/format");
 const U timeout=std::stoull(argv[12]);
 if(mode!=0||c0||!partial)throw std::runtime_error("aligned MXRot MXFP4, no C0, prefix mode required");
 std::ofstream trace;
 if(argc==14) {
  trace.open(argv[13]);
  if(!trace)throw std::runtime_error("cannot write DDR trace");
 }
 if(!timeout && 500!=500)throw std::runtime_error("clock projection requires the row policy");
 RankRowPolicy rank(timeout,argc==14?&trace:nullptr,1200,500,8);
 const std::array<U,3> read_base={0x110000000ull,0x230000000ull,0x340000000ull};
 const U write_base=0x560000000ull;
 U out_m=0,out_n=0,out_row=0;
 std::vector<U> addresses;
 Core core(mode);FIFO scratch(4,128),output(2,1024);
 bool staged=false,converted=false,half_ready=false;
 int cs=1,mover=0,row=0,half=0,wrow=0,mblock=0,mword=0,mr_rows=0;
 U mb=0,nb=0,kb=0,matrix=0;bool core_done=false,finished=false,mr_c0=false,mr_b=false;
 int gb=0;bool eligible=false;U gb_bytes=32,gb_index=0,hits=0,fills=0;U valid_words=0;
 int owner=0;bool locked=false,locked_write=false,write_sent=false;U response_at=0;
 int line_kind=-1,gb_kind=-1;U line_index=0,gb_line_index=0;
 U requests=0,reads=0,writes=0,logical=0,req_stall=0,rsp_wait=0,fronts=0,segments=0;
 std::array<U,4> phases{};std::array<U,6> aggregate{};
 std::vector<std::pair<U,int>> timeline;std::vector<std::array<U,6>> segment_metrics;
 const U groups=K/32;
 const bool lease_eligible=groups*(N/32)>128 && std::min<U>(32,M)*groups>3456;
 const U row_step=N>32 && 24*groups==3456 && 32*groups>3456 ? 24 :
              N>=3*K && 28*groups<=3456+128 && 32*groups>3456 ? 29 : 32;
 const U legacy_loan=!lease_eligible ? 0 : K>16384 ? 4096 : K==16384 ? 3328 : K==14336 ? 448 : 0;
 const U needed=std::min<U>(row_step,M)*groups;
 const bool can_extend=lease_eligible && row_step==32 && needed>3456;
 const U cap=K>4096 && K<=8192 ? MID_CAP : LOAN_CAP;
 const U request=can_extend && (FIT_ONLY==0 || needed<=7552) ? std::min<U>(needed-3456,cap) : 0;
 const U loan=std::max(legacy_loan,request);
 const U a_capacity=3456+loan;
 for(U relative=1;relative<=maxcycles;++relative){U cycle=command+relative;int live=std::min<U>(row_step,M-mb);
  bool ar=!((U(live)*(K/32)<=a_capacity||(partial&&(kb/32)*live+2*live<=a_capacity))&&nb!=0),br=!((K/32)*(N/32)<=128&&mb!=0);
  bool last=kb+32>=K,need_c0=c0&&kb==0;
  auto e=core.outputs();e.weight=e.weight&&!core.bcached;e.meta=e.meta&&!core.bcached;
  bool tile=cs==1&&mover==0,core_cmd=cs==2&&e.cmd;
  bool raw_ready=cs==3&&e.raw,weight_ready=cs==3&&e.weight,meta_ready=cs==3&&e.meta,c0_ready=cs==3&&e.c0;
  bool mover_req=mover==1||mover==4||mover==7||mover==10,mover_rsp=mover==2||mover==5||mover==8||mover==11;
  int kind=mover==1?0:mover==4?1:mover==7?2:mover==10?3:-1;
  bool gb_ready=gb==0,gb_response=gb==6,write_valid=output.valid&&!write_sent&&half_ready;
  bool collect_first=output.valid&&!half_ready;
  bool select_write=locked?locked_write:write_valid;
  bool cache_hit=gb_kind==line_kind && gb_line_index==line_index;
  bool mem_valid=owner==0&&(select_write?write_valid:gb==3&&!cache_hit);
  bool mem_ready=owner==0&&(!stalls||((cycle-1)%7!=1&&(cycle-1)%7!=2));
  bool accept=mem_valid&&mem_ready,response=response_at&&cycle>=response_at;
  bool read_response=(owner==1&&response)||owner==3,write_ack=owner==2&&response;
  bool read_accept=owner==0&&!select_write&&gb==3&&(cache_hit||mem_ready);
  bool complete=finished&&mover==0&&owner==0&&output.idle()&&!staged&&!converted&&!half_ready&&scratch.idle()&&gb==0;
  ++phases[cs];if(cs)++matrix;if(scratch.valid&&raw_ready)++fronts;
  int old_gb=gb,old_mover=mover,old_cs=cs;bool old_done=core.done;
  bool old_scratch_ready=scratch.ready(),old_output_ready=(!staged || !converted || output.ready()),old_core_output=cs==3&&e.out,old_scratch_valid=scratch.valid;
  if(mem_valid&&!mem_ready)++req_stall;if((owner==1||owner==2)&&!response)++rsp_wait;
  if(mem_valid&&!mem_ready){locked=true;locked_write=select_write;}
  if(read_accept){logical+=gb_bytes;if(cache_hit)owner=3;}
  if(accept){locked=false;owner=select_write?2:1;const U address=select_write
     ?write_base+2*((out_m+out_row)*N+out_n):read_base.at(gb_kind)+64*gb_line_index;
   if(record)addresses.push_back(address);
   const U link=8;
   const U ddr_arrival=relative+(select_write?link:0);
   U delay=link+(timeout?rank.request(ddr_arrival,address,select_write):ddr_wait_cycles(ddr_arrival,select_write));response_at=cycle+delay+2;
   if(record)timeline.emplace_back(cycle,select_write);++requests;
   if(select_write){++writes;write_sent=true;}else ++reads;
  }
  if((read_response&&old_gb==4)||write_ack){
   if(owner==1){line_kind=gb_kind;line_index=gb_line_index;}
   owner=0;response_at=0;}if(collect_first)half_ready=true;
  if(write_ack){
   write_sent=false;half_ready=false;
   if(out_row+1<row_step && out_m+out_row+1<M) ++out_row;
   else {out_row=0;if(out_n+32<N)out_n+=32;else{out_n=0;out_m+=row_step;}}
  }
  if(old_gb==0&&mover_req){U offset=kind==1?(nb*K+(kb+wrow)*32)/2:0;
   eligible=kind==1&&offset<131072;gb_bytes=32;gb_index=offset/32;
   U req_offset=kind==0?2*((mb+row)*K+kb)+32*half:kind==1?offset:
                kind==2?2*((kb/32)*N+nb)+32*mblock:0;
   gb_kind=kind;gb_line_index=req_offset/64;
   if(eligible&&gb_index<valid_words){gb=1;++hits;}else gb=3;
  }else if(old_gb==1)gb=2;
  else if(old_gb==2)gb=6;
  else if(old_gb==3&&read_accept)gb=4;
  else if(old_gb==4&&read_response)gb=eligible?5:6;
  else if(old_gb==5){if(gb_index==valid_words)++valid_words;++fills;gb=6;}
  else if(old_gb==6&&mover_rsp)gb=0;
  scratch.tick(old_mover==3,raw_ready);
  bool output_space=!converted || output.ready();
  output.tick(converted,write_ack||collect_first);
  if(output_space)converted=staged;
  if(old_output_ready)staged=old_core_output;
  if(old_mover==0&&old_cs==1){mr_rows=live;mr_c0=need_c0;mr_b=br;row=half=wrow=mblock=mword=0;mover=ar?1:br?4:need_c0?10:0;}
  else if((old_mover==1||old_mover==4||old_mover==7||old_mover==10)&&gb_ready)mover=old_mover+1;
  else if(old_mover==2&&gb_response){if(half)mover=3;else{half=1;mover=1;}}
  else if(old_mover==3&&old_scratch_ready){half=0;if(row+1<mr_rows){++row;mover=1;}else{row=0;mover=mr_b?4:mr_c0?10:0;}}
  else if(old_mover==5&&gb_response){mover=6;}
  else if(old_mover==6&&weight_ready){if(wrow==30)mover=7;else{wrow+=2;mover=4;}}
  else if(old_mover==8&&gb_response){mword=0;mover=9;}
  else if(old_mover==9&&meta_ready){if(mword!=15)++mword;else if(mblock!=1){++mblock;mover=7;}else{row=half=0;mover=mr_c0?10:0;}}
  else if(old_mover==11&&gb_response)mover=12;
  else if(old_mover==12&&c0_ready){if(!half){half=1;mover=10;}else if(row+1<mr_rows){++row;half=0;mover=10;}else mover=0;}
  core.tick(cycle,{old_cs==2,live,kb==0,last,!ar,need_c0,old_scratch_valid&&old_cs==3,old_mover==6&&old_cs==3,old_mover==9&&old_cs==3,old_mover==12&&old_cs==3,old_output_ready&&old_cs==3});
  if(core_cmd){core.bcached=!br;if(!br){core.w=16;core.m=32;}}
  if(old_cs==1&&tile)cs=2;
  else if(old_cs==2&&e.cmd)cs=3;
  else if(old_cs==3&&old_done){++segments;for(int i=0;i<6;++i)aggregate[i]+=core.counters[i];if(record)segment_metrics.push_back(core.counters);
   if(kb+32<K){kb+=32;cs=1;}else if(nb+32<N){kb=0;nb+=32;cs=1;}else if(mb+row_step<M){kb=nb=0;mb+=row_step;cs=1;}else{cs=0;core_done=true;}
  }
  if(core_done&&old_cs==0){finished=true;core_done=false;}
  if (owner==1 && gb==4 && cs==3 && core.state==1 &&
      (mover==2 || mover==5 || mover==8) && core.quant.empty() &&
      scratch.idle() && !staged && !converted && output.state==0 && output.count==0 &&
      (core.q!=core.rows || core.w!=16 || core.m!=32) && response_at>cycle+1) {
   const U gap=std::min(response_at-cycle-1,maxcycles-relative);
   phases[3]+=gap;matrix+=gap;rsp_wait+=gap;
   core.counters[0]+=gap;core.counters[1]+=gap;
   relative+=gap;
  }
  if(complete){
   std::cout<<"{\"total_cycles\":"<<relative<<",\"matrix_cycles\":"<<matrix<<",\"request_stall_cycles\":"<<req_stall<<",\"response_wait_cycles\":"<<rsp_wait
    <<",\"frontend_groups\":"<<fronts<<",\"GB_hits\":"<<hits<<",\"GB_fills\":"<<fills<<",\"output_fifo_high_water\":"<<output.high<<",\"scratch_high_water\":"<<scratch.high
    <<",\"segments\":"<<segments<<",\"read_requests\":"<<reads<<",\"write_requests\":"<<writes<<",\"logical_read_bytes\":"<<logical;
   std::cout<<",\"controller_cycles\":{";for(int i=0;i<4;++i){if(i)std::cout<<",";std::cout<<"\"controller_"<<i<<"\":"<<phases[i];}std::cout<<"}";
   std::cout<<",\"aggregate_segment_metrics\":[";for(int i=0;i<6;++i){if(i)std::cout<<",";std::cout<<aggregate[i];}std::cout<<"]";
   if(timeout){
    rank.finish(relative+1);
    std::cout<<",\"ddr_acts\":"<<rank.acts<<",\"ddr_active_cycles\":"<<rank.active_cycles
             <<",\"ddr_refreshes\":"<<rank.refreshes<<",\"ddr_active_pd_cycles\":"<<rank.active_pd_cycles;
   }
   if(record){
    std::cout<<",\"addresses\":[";
    for(U i=0;i<addresses.size();++i){if(i)std::cout<<",";std::cout<<addresses[i];}
    std::cout<<"]";
   }
   if(record){std::cout<<",\"request_timeline\":[";bool sep=false;for(auto x:timeline){if(sep)std::cout<<",";sep=true;std::cout<<"["<<x.first<<","<<x.second<<"]";}std::cout<<"]";
    std::cout<<",\"segment_phase_counters\":[";sep=false;for(auto x:segment_metrics){if(sep)std::cout<<",";sep=true;std::cout<<"["<<x[1]<<","<<x[2]<<","<<x[3]<<","<<x[4]<<"]";}std::cout<<"]";}
   std::cout<<"}\n";return 0;
  }
 }
 throw std::runtime_error("finite cycle guard exceeded");
 }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}

#include "bspline_opt/bspline_optimizer.h"
#include "snapshot_reader.h"
#include <iostream>
using namespace ego_planner;
static void require(bool v,const std::string &s){if(!v)throw std::runtime_error(s);}
int main(int argc,char **argv) {
 try {
  if(argc!=3)throw std::runtime_error("usage: rebound_snapshot_replay SNAPSHOT_DIR RESULT_JSON");
  ros::Time::init(); // Time library only: no ros::init, NodeHandle, master, or node.
  Reader in(argv[1]);std::string dir=argv[1];dir=dir.substr(0,dir.find_last_of('/'));
  const auto mapname=in.meta.at("map_ref");require(mapname.find('/')==std::string::npos,"unsafe map reference");Reader map(dir+"/"+mapname);
  require(mapname=="map_"+snapshot::hash(map.manifest.data(),map.manifest.size()),"map manifest identity mismatch");
  // Fail closed if actual algorithm source differs from the recorded run.
  std::istringstream lines(in.manifest);std::string line;
  while(std::getline(lines,line))if(line.compare(0,12,"file_sha256 ")==0){std::istringstream t(line);std::string tag,path,hash;t>>tag>>path>>hash;if(path.find("/src/")!=std::string::npos)require(snapshot::fileHash(path)==hash,"source mismatch: "+path);}
  GridMap::Ptr grid(new GridMap);
  auto &mp=grid->mp_;auto &md=grid->md_;
  mp.map_origin_=map.matrix<double>("map_origin");
  mp.map_size_=map.matrix<double>("map_size");
  mp.map_min_boundary_=map.matrix<double>("map_min_boundary");
  mp.map_max_boundary_=map.matrix<double>("map_max_boundary");
  mp.local_update_range_=map.matrix<double>("local_update_range");
  mp.map_voxel_num_=map.matrix<int>("map_voxel_num");
  md.local_bound_min_=map.matrix<int>("local_bound_min");
  md.local_bound_max_=map.matrix<int>("local_bound_max");
  mp.resolution_=map.get<double>("resolution");
  mp.resolution_inv_=map.get<double>("resolution_inv");
  mp.obstacles_inflation_=map.get<double>("obstacles_inflation");
  mp.ground_height_=map.get<double>("ground_height");
  mp.virtual_ceil_height_=map.get<double>("virtual_ceil_height");
  mp.virtual_ceil_yp_=map.get<double>("virtual_ceil_yp");
  mp.virtual_ceil_yn_=map.get<double>("virtual_ceil_yn");
  mp.local_map_margin_=map.get<int>("local_map_margin");mp.frame_id_=map.meta.at("frame_id");
  auto mb=map.blocks.at("occupancy_buffer_inflate");md.occupancy_buffer_inflate_.assign(map.data.begin()+mb.offset,map.data.begin()+mb.offset+mb.length);
  require(mb.length==map.get<size_t>("buffer_length")&&mb.length==size_t(mp.map_voxel_num_.prod()),"map length mismatch");
  snapshot::Bundle roundtrip;grid->exportReboundSnapshot(roundtrip);
  require(roundtrip.bytes==map.data && roundtrip.manifest.str()==map.manifest,"map roundtrip mismatch");
  BsplineOptimizer opt;opt.grid_map_=grid;
  SwarmTrajData swarm;require(in.get<size_t>("swarm_container_size")==0,"nonempty swarm outside supported replay boundary");opt.swarm_trajs_=&swarm;
  opt.cps_.resize(in.get<int>("cps.size"));opt.cps_.points=in.matrix<double>("cps.points");opt.cps_.clearance=in.get<double>("cps.clearance");
  require(in.get<size_t>("cps.base_point.outer_size")==size_t(opt.cps_.size)&&in.get<size_t>("cps.direction.outer_size")==size_t(opt.cps_.size),"CP outer sizes");
  for(int i=0;i<opt.cps_.size;++i){
    auto base="cps.base_point."+std::to_string(i),direction="cps.direction."+std::to_string(i);
    for(size_t j=0;j<in.get<size_t>(base+".size");++j)opt.cps_.base_point[i].push_back(in.matrix<double>(base+"."+std::to_string(j)));
    for(size_t j=0;j<in.get<size_t>(direction+".size");++j)opt.cps_.direction[i].push_back(in.matrix<double>(direction+"."+std::to_string(j)));
    opt.cps_.flag_temp[i]=in.get<unsigned char>("cps.flag_temp."+std::to_string(i));
  }
  require(in.get<size_t>("cps.flag_temp.size")==size_t(opt.cps_.size),"CP flag size");
  opt.order_=in.get<int>("order");
  opt.drone_id_=in.get<int>("drone_id");
  opt.iter_num_=in.get<int>("iter_num");
  opt.variable_num_=in.get<int>("variable_num");
  opt.bspline_interval_=in.get<double>("bspline_interval");
  opt.lambda1_=in.get<double>("lambda1");
  opt.lambda2_=in.get<double>("lambda2");
  opt.lambda3_=in.get<double>("lambda3");
  opt.lambda4_=in.get<double>("lambda4");
  opt.new_lambda2_=in.get<double>("new_lambda2");
  opt.max_vel_=in.get<double>("max_vel");
  opt.max_acc_=in.get<double>("max_acc");
  opt.dist0_=in.get<double>("dist0");
  opt.swarm_clearance_=in.get<double>("swarm_clearance");
  opt.min_cost_=in.get<double>("min_cost");
  opt.min_ellip_dist_=in.get<double>("min_ellip_dist");
  opt.local_target_pt_=in.matrix<double>("local_target_pt");opt.hard_terminal_boundary_=in.get<bool>("hard_terminal_boundary");
  require(!opt.hard_terminal_boundary_&&opt.order_==3&&opt.cps_.size==10,"only A baseline supported");
  require(in.get<int>("start_id")==3&&in.get<int>("end_id")==10&&opt.variable_num_==21,"unexpected variable layout");
  auto qb=in.blocks.at("q");require(qb.length==21*sizeof(double)&&!std::memcmp(in.data.data()+qb.offset,opt.cps_.points.data()+9,qb.length),"q/CP mismatch");
  require(in.get<int>("restart_nums")==0&&in.get<int>("rebound_times")==0&&in.get<int>("solve_id")==1,"only initial solve supported");
  require(opt.iter_num_==0&&opt.min_cost_==std::numeric_limits<double>::max()&&opt.min_ellip_dist_==INIT_min_ellip_dist_,"reset state mismatch");
  require(!in.get<bool>("flag_force_return")&&!in.get<bool>("flag_occ")&&!in.get<bool>("success"),"flag reset mismatch");
  require(opt.new_lambda2_==opt.lambda2_,"initial running lambda mismatch");
  lbfgs::lbfgs_parameter_t params,actual;lbfgs::lbfgs_load_default_parameters(&actual);actual.mem_size=16;actual.max_iterations=200;actual.g_epsilon=0.01;
  params.mem_size=in.get<int>("lbfgs.mem_size");require(params.mem_size==actual.mem_size,"production LBFGS override mismatch: mem_size");
  params.g_epsilon=in.get<double>("lbfgs.g_epsilon");require(params.g_epsilon==actual.g_epsilon,"production LBFGS override mismatch: g_epsilon");
  params.past=in.get<int>("lbfgs.past");require(params.past==actual.past,"production LBFGS override mismatch: past");
  params.delta=in.get<double>("lbfgs.delta");require(params.delta==actual.delta,"production LBFGS override mismatch: delta");
  params.max_iterations=in.get<int>("lbfgs.max_iterations");require(params.max_iterations==actual.max_iterations,"production LBFGS override mismatch: max_iterations");
  params.max_linesearch=in.get<int>("lbfgs.max_linesearch");require(params.max_linesearch==actual.max_linesearch,"production LBFGS override mismatch: max_linesearch");
  params.min_step=in.get<double>("lbfgs.min_step");require(params.min_step==actual.min_step,"production LBFGS override mismatch: min_step");
  params.max_step=in.get<double>("lbfgs.max_step");require(params.max_step==actual.max_step,"production LBFGS override mismatch: max_step");
  params.f_dec_coeff=in.get<double>("lbfgs.f_dec_coeff");require(params.f_dec_coeff==actual.f_dec_coeff,"production LBFGS override mismatch: f_dec_coeff");
  params.s_curv_coeff=in.get<double>("lbfgs.s_curv_coeff");require(params.s_curv_coeff==actual.s_curv_coeff,"production LBFGS override mismatch: s_curv_coeff");
  params.xtol=in.get<double>("lbfgs.xtol");require(params.xtol==actual.xtol,"production LBFGS override mismatch: xtol");
  require(in.get<size_t>("summary.astar_calls")==0&&!in.get<bool>("summary.swarm_time_branch"),"original time dependent path");
  opt.a_star_.reset(new AStar);opt.a_star_->initGridMap(grid,Eigen::Vector3i(100,100,100));
  opt.beginReboundObservation(in.get<unsigned int>("attempt_id"),in.get<int>("trajectory_id"));opt.setReboundObservationCandidate(in.get<int>("candidate_id"));
  opt.rebound_observation_->snapshot_failed=true; // Test diagnostics: disable disk snapshots only.
  double cost;bool ok=opt.rebound_optimize(cost);
  auto &obs=*opt.rebound_observation_;
  int result=999999;for(const auto &l:obs.records){auto p=l.find("event=solve_end result=");if(p!=std::string::npos)result=std::stoi(l.substr(p+std::string("event=solve_end result=").size()));}
  require(obs.solve==1&&opt.a_star_->rounds_==0,"replay entered restart/Astar: outside exact boundary");
  require(obs.accepted_batch_dropped==0&&obs.latest.evaluation==obs.evaluations,"incomplete final accepted snapshot");
  std::ofstream out(argv[2]);out<<std::setprecision(17);
  out<<"{\"snapshot_load\":true,\"map_restore\":true,\"success\":"<<(ok?"true":"false")<<",\"solver_return\":"<<result<<",\"accepted_steps\":"<<obs.accepted_batch_total<<",\"evaluations\":"<<obs.evaluations<<",\"interval\":"<<opt.bspline_interval_<<",\"degree\":"<<opt.order_<<",\"cost_total\":"<<cost<<",\"cost_components\":[";
  for(int c=0;c<6;++c){if(c)out<<",";out<<obs.latest.costs[c];}out<<"],\"cp\":[";
  for(int i=0;i<opt.cps_.size;++i){if(i)out<<",";out<<"["<<opt.cps_.points(0,i)<<","<<opt.cps_.points(1,i)<<","<<opt.cps_.points(2,i)<<"]";}out<<"]}\n";out.close();require(bool(out),"result write failure");
  std::cout<<"REPLAY_RESULT="<<argv[2]<<"\n";return 0;
 }catch(const std::exception &e){std::cerr<<"REPLAY_FAILED="<<e.what()<<"\n";return 2;}
}

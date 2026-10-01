#ifndef _PLANNER_MANAGER_H_
#define _PLANNER_MANAGER_H_

#include <stdlib.h>

#include <bspline_opt/bspline_optimizer.h>
#include <bspline_opt/fixed_terminal_recovery.h>
#include <bspline_opt/uniform_bspline.h>
#include <traj_utils/DataDisp.h>
#include <plan_env/grid_map.h>
#include <plan_env/obj_predictor.h>
#include <traj_utils/plan_container.hpp>
#include <ros/ros.h>
#include <traj_utils/planning_visualization.h>

namespace ego_planner
{

  // Fast Planner Manager
  // Key algorithms of mapping and planning are called

  class EGOPlannerManager
  {
    // SECTION stable
  public:
    EGOPlannerManager();
    ~EGOPlannerManager();

    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    /* main planning interface */
    bool reboundReplan(Eigen::Vector3d start_pt, Eigen::Vector3d start_vel, Eigen::Vector3d start_acc,
                       Eigen::Vector3d end_pt, Eigen::Vector3d end_vel, bool flag_polyInit, bool flag_randomPolyTraj);
    bool EmergencyStop(Eigen::Vector3d stop_pos);
    bool planGlobalTraj(const Eigen::Vector3d &start_pos, const Eigen::Vector3d &start_vel, const Eigen::Vector3d &start_acc,
                        const Eigen::Vector3d &end_pos, const Eigen::Vector3d &end_vel, const Eigen::Vector3d &end_acc);
    bool planGlobalTrajWaypoints(const Eigen::Vector3d &start_pos, const Eigen::Vector3d &start_vel, const Eigen::Vector3d &start_acc,
                                 const std::vector<Eigen::Vector3d> &waypoints, const Eigen::Vector3d &end_vel, const Eigen::Vector3d &end_acc);

    void initPlanModules(ros::NodeHandle &nh, PlanningVisualization::Ptr vis = NULL);

    void deliverTrajToOptimizer(void) { bspline_optimizer_->setSwarmTrajs(&swarm_trajs_buf_); };

    void setDroneIdtoOpt(void) { bspline_optimizer_->setDroneId(pp_.drone_id); }

    double getSwarmClearance(void) { return bspline_optimizer_->getSwarmClearance(); }

    bool fixedTerminalRecoveryEnabled() const { return fixed_terminal_recovery_; }
    bool terminalRecoveryFailed() const { return fixed_terminal_recovery_ && recovery_status_ != FixedTerminalRecovery::Status::SUCCESS; }
    bool diagnosticStageDumpEnabled(void) const { return diagnostic_stage_dump_; }
    void setDiagnosticOdom(const Eigen::Vector3d &odom_pos, const Eigen::Vector3d &odom_vel);

    bool checkCollision(int drone_id);
    

    PlanParameters pp_;
    LocalTrajData local_data_;
    GlobalTrajData global_data_;
    GridMap::Ptr grid_map_;
    fast_planner::ObjPredictor::Ptr obj_predictor_;    
    SwarmTrajData swarm_trajs_buf_;

  private:
    /* main planning algorithms & modules */
    PlanningVisualization::Ptr visualization_;

    // ros::Publisher obj_pub_; //zx-todo 

    BsplineOptimizer::Ptr bspline_optimizer_;

    int continous_failures_count_{0};

    bool diagnostic_stage_dump_{false};
    bool refine_failure_fallback_{false};
    bool fixed_terminal_recovery_{false};
    FixedTerminalRecovery::Status recovery_status_{FixedTerminalRecovery::Status::SUCCESS};
    uint32_t diagnostic_attempt_counter_{0};
    uint32_t diagnostic_current_attempt_id_{0};
    ros::Time diagnostic_attempt_start_time_;
    Eigen::Vector3d diagnostic_odom_pos_{Eigen::Vector3d::Zero()};
    Eigen::Vector3d diagnostic_odom_vel_{Eigen::Vector3d::Zero()};
    bool diagnostic_have_odom_{false};
    Eigen::Vector3d diagnostic_start_pt_{Eigen::Vector3d::Zero()};
    Eigen::Vector3d diagnostic_local_target_pt_{Eigen::Vector3d::Zero()};
    std::vector<Eigen::Vector3d> diagnostic_start_end_derivatives_;
    double diagnostic_cps_dist_{0.0};
    int diagnostic_selected_candidate_index_{-1};
    double diagnostic_selected_candidate_cost_{0.0};
    bool diagnostic_refine_called_{false};
    int diagnostic_refine_solver_result_{0};
    ros::Publisher diagnostic_post_init_pub_;
    ros::Publisher diagnostic_post_rebound_pub_;
    ros::Publisher diagnostic_post_lengthen_pub_;
    ros::Publisher diagnostic_post_reparam_pub_;
    ros::Publisher diagnostic_post_refine_pub_;

    void dumpDiagnosticStage(const std::string &stage, UniformBspline trajectory,
                             ros::Publisher &publisher, double ts);

    void updateTrajInfo(const UniformBspline &position_traj, const ros::Time time_now);

    void reparamBspline(UniformBspline &bspline, vector<Eigen::Vector3d> &start_end_derivative, double ratio, Eigen::MatrixXd &ctrl_pts, double &dt,
                        double &time_inc);

    bool refineTrajAlgo(UniformBspline &traj, vector<Eigen::Vector3d> &start_end_derivative, double ratio, double &ts,
                        Eigen::MatrixXd &optimal_control_points, int *solver_result);

    // !SECTION stable

    // SECTION developing

  public:
    typedef unique_ptr<EGOPlannerManager> Ptr;

    // !SECTION
  };
} // namespace ego_planner

#endif

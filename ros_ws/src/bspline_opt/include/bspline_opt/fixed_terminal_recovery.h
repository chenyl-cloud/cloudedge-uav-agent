#pragma once

#include <bspline_opt/bspline_optimizer.h>
#include <functional>
#include <limits>
#include <cmath>

namespace ego_planner {

// Shared by the production manager and offline regression executable. No ROS
// lifecycle, parameter reads, objective changes, or free-terminal fallback.
class FixedTerminalRecovery {
public:
  enum class Status { SUCCESS, INVALID_INPUT, RECOVERY_EXHAUSTED, FINAL_VALIDATION_FAILED };
  struct Validation {
    bool valid=false, native=false, robust=false, boundary=false, geometry=false, safe=false;
    double vmax=0, amax=0, ratio=0, p_error=0, v_error=0, a_error=0;
    bool eligible() const { return valid && native && boundary && geometry && safe; }
  };
  struct Result {
    Status status=Status::INVALID_INPUT;
    UniformBspline trajectory;
    Validation validation;
    int recovery_attempts=0, refine_solver=0;
    bool refined=false, rollback=false;
    bool success() const { return status==Status::SUCCESS; }
  };
  using Observer=std::function<void(const std::string &, UniformBspline, const Validation &)>;
  using Boundary=Eigen::Matrix<double,3,6>;

  static Boundary boundaryValues(UniformBspline c) {
    auto v=c.getDerivative(); auto a=v.getDerivative(); double T=c.getTimeSum();
    Boundary b;
    b<<c.evaluateDeBoorT(0),c.evaluateDeBoorT(T),v.evaluateDeBoorT(0),v.evaluateDeBoorT(T),a.evaluateDeBoorT(0),a.evaluateDeBoorT(T);
    return b;
  }

  // Cubic derivative roots give curve extrema, not a sample-only peak guard.
  static Eigen::Matrix<double,2,3> curveBounds(UniformBspline c) {
    Eigen::Matrix<double,2,3> b;
    b.row(0).setConstant(std::numeric_limits<double>::infinity()); b.row(1).setConstant(-std::numeric_limits<double>::infinity());
    auto u=c.getKnot(); int n=c.getControlPoint().cols();
    Eigen::Matrix4d V; V<<1,0,0,0,1,1./3,1./9,1./27,1,2./3,4./9,8./27,1,1,1,1;
    for(int k=3;k<n;++k) {
      double lo=u[k]-u[3],hi=u[k+1]-u[3],w=hi-lo;
      Eigen::Matrix<double,4,3> y;
      for(int j=0;j<4;++j)y.row(j)=c.evaluateDeBoorT(lo+w*j/3).transpose();
      Eigen::Matrix<double,4,3> coef=V.fullPivLu().solve(y);
      for(int axis=0;axis<3;++axis) {
        std::vector<double> ts={0,1}; double a=3*coef(3,axis),d=2*coef(2,axis),e=coef(1,axis);
        if(std::abs(a)<1e-14) { if(std::abs(d)>1e-14)ts.push_back(-e/d); }
        else { double disc=d*d-4*a*e; if(disc>=0) {ts.push_back((-d+std::sqrt(disc))/(2*a));ts.push_back((-d-std::sqrt(disc))/(2*a));} }
        for(double t:ts)if(t>=0&&t<=1) {
          double value=c.evaluateDeBoorT(lo+w*t)[axis];
          b(0,axis)=std::min(b(0,axis),value); b(1,axis)=std::max(b(1,axis),value);
        }
      }
    }
    return b;
  }

  static bool validRepresentation(UniformBspline c,int count) {
    auto q=c.getControlPoint(); auto u=c.getKnot();
    if(count<7 || q.rows()!=3 || q.cols()!=count || u.size()!=count+4 || !q.allFinite() || !u.allFinite())return false;
    for(int j=1;j<u.size();++j)if(!(u[j]>u[j-1]))return false;
    return std::isfinite(c.getTimeSum()) && c.getTimeSum()>0;
  }

  // Preflight the existing lengthenTime knot arithmetic, before constructing a
  // trajectory candidate. num1/num2 are the existing primitive's fixed indices.
  static bool boundedLengthenRatio(UniformBspline c,double requested,double cap,double &ratio) {
    auto u=c.getKnot();const int first=5,last=u.size()-1-5;
    const double T=c.getTimeSum();
    if(last<=first||!std::isfinite(requested)||requested<1||!std::isfinite(cap)||cap<T)return false;
    const double span=u[last]-u[first];if(!(span>0))return false;
    ratio=std::min(requested,1+(cap-T)/span);
    for(int retry=0;retry<8;++retry) {
      auto knots=u.eval();double delta=(ratio-1)*span,inc=delta/(last-first);
      for(int j=first+1;j<=last;++j)knots[j]+=(j-first)*inc;
      for(int j=last+1;j<knots.size();++j)knots[j]+=delta;
      if(knots.allFinite()&&knots[c.getControlPoint().cols()]-knots[3]<=cap)return true;
      ratio=std::nextafter(ratio,1.);
    }
    return false;
  }

  // Match setUniformBspline's repeated additions, including rounding, before
  // parameterization or construction. Never generate an over-budget candidate.
  static bool boundedInterval(double &h,int segments,double cap) {
    if(!std::isfinite(h)||h<=0||!std::isfinite(cap))return false;
    for(int retry=0;retry<8;++retry) {
      double T=0;for(int j=0;j<segments;++j)T+=h;
      if(T<=cap)return true;
      h=std::nextafter(h,0.);
    }
    return false;
  }

  static Result run(UniformBspline original, UniformBspline boundary_reference,
                    const std::vector<Eigen::Vector3d> &requested, BsplineOptimizer &opt,
                    double max_vel,double max_acc,double tolerance,const Observer &observe=Observer()) {
    Result result;
    int count=original.getControlPoint().cols();
    if(!validRepresentation(original,count)||!validRepresentation(boundary_reference,count)||
       !std::isfinite(max_vel)||!std::isfinite(max_acc)||max_vel<=0||max_acc<=0||
       !std::isfinite(tolerance)||tolerance<0||requested.size()!=4)return result;
    for(const auto &d:requested)if(!d.allFinite())return result;
    const int segments=count-3;
    const double h0=original.getInterval();
    const double max_duration=2*original.getTimeSum();
    if(!std::isfinite(h0)||h0<=0)return result;
    const Boundary target=boundaryValues(boundary_reference);
    const auto envelope=curveBounds(original);
    const Eigen::MatrixXd initial_cp=original.getControlPoint();
    const Eigen::Vector3d reference_min=initial_cp.rowwise().minCoeff(),reference_max=initial_cp.rowwise().maxCoeff();
    if(!target.allFinite()||!envelope.allFinite())return result;

    auto repair=[&](Eigen::MatrixXd q,double h) {
      for(int side=0;side<2;++side) {
        Eigen::Vector3d p=target.col(side),v=target.col(2+side),a=target.col(4+side);int j=side?q.cols()-3:0;
        q.col(j)=p-h*v+h*h*a/3.;q.col(j+1)=p-h*h*a/6.;q.col(j+2)=p+h*v+h*h*a/3.;
      }
      return q;
    };
    auto check=[&](UniformBspline c,const std::string &stage) {
      Validation r; r.valid=validRepresentation(c,count) && c.getTimeSum()<=max_duration;
      if(r.valid) {
        auto q=c.getControlPoint();auto u=c.getKnot();
        c.setPhysicalLimits(max_vel,max_acc,tolerance);r.native=c.checkFeasibility(r.ratio,false);
        auto v=c.getDerivative();auto a=v.getDerivative();
        r.vmax=v.getControlPoint().cwiseAbs().maxCoeff();r.amax=a.getControlPoint().cwiseAbs().maxCoeff();
        r.valid=std::isfinite(r.vmax)&&std::isfinite(r.amax)&&std::isfinite(r.ratio);
        r.robust=r.native&&r.vmax<=max_vel&&r.amax<=max_acc;
        auto b=boundaryValues(c);r.p_error=(b.leftCols(2)-target.leftCols(2)).cwiseAbs().maxCoeff();
        r.v_error=(b.middleCols(2,2)-target.middleCols(2,2)).cwiseAbs().maxCoeff();r.a_error=(b.rightCols(2)-target.rightCols(2)).cwiseAbs().maxCoeff();
        double hmin=std::numeric_limits<double>::infinity();for(int j=1;j<u.size();++j)hmin=std::min(hmin,u[j]-u[j-1]);
        double ep=4096*std::numeric_limits<double>::epsilon()*std::max(1.,q.cwiseAbs().maxCoeff());
        r.boundary=b.allFinite()&&r.p_error<=ep&&r.v_error<=ep/std::min(1.,hmin)&&r.a_error<=ep/std::min(1.,hmin*hmin);
        // Absolute containment margin [m] for extrema shifts from retiming/fitting.
        // This is not an obstacle clearance; boundary identity still uses ep.
        const double geometry_margin = 1e-3;
        auto box=curveBounds(c);r.geometry=box.allFinite();
        for(int j=0;j<3;++j)r.geometry=r.geometry&&box(0,j)>=reference_min[j]-geometry_margin&&box(1,j)<=reference_max[j]+geometry_margin;
        r.geometry=r.geometry&&box(1,0)<=envelope(1,0)+geometry_margin&&box(1,2)<=envelope(1,2)+geometry_margin;
        if(r.valid)r.safe=opt.checkRefineCollisionFree(c); // Existing first-2/3 safety scope.
      }
      if(observe)observe(stage,c,r);
      return r;
    };
    auto finish=[&](UniformBspline c,bool require_margin,const std::string &stage) {
      result.validation=check(c,stage); // Recheck safety on rollback, not cached status.
      c.setPhysicalLimits(max_vel,max_acc,tolerance);double ratio;
      const bool final_guard=result.validation.valid&&c.checkFeasibility(ratio,false);
      if(result.validation.eligible()&&(!require_margin||result.validation.robust)&&final_guard) {
        result.trajectory=c;result.status=Status::SUCCESS;
      } else result.status=Status::FINAL_VALIDATION_FAILED;
      return result;
    };
    Validation initial=check(original,"POST_REBOUND");
    if(!initial.valid||!initial.boundary)return result;
    if(initial.eligible())return finish(original,false,"FINAL_REBOUND");
    // A dynamically feasible but unsafe/invalid-geometry path cannot be cured
    // by treating checkFeasibility's PASS ratio sentinel as a retiming request.
    if(initial.native) {result.status=Status::FINAL_VALIDATION_FAILED;return result;}

    UniformBspline saved;
    bool have_saved=false;
    auto save=[&](UniformBspline c,const Validation &v) {
      if(v.eligible()&&v.robust){saved=c;have_saved=true;}
    };
    auto fallback=[&](Status failure) {
      if(have_saved){result.rollback=true;return finish(saved,true,"FINAL_ROLLBACK");}
      result.status=failure;return result;
    };
    try {
      UniformBspline lengthened=original;
      double lengthen_ratio;
      bool lengthen_ok=boundedLengthenRatio(original,initial.ratio,max_duration,lengthen_ratio);
      Validation cr;UniformBspline checkpoint;
      bool have=false;
      if(lengthen_ok) {
        lengthened.lengthenTime(lengthen_ratio);
        auto lv=check(lengthened,"POST_LENGTHEN");save(lengthened,lv);
        if(observe)observe("PRE_REPARAM",lengthened,lv);
        double dt=lengthened.getTimeSum()/segments;
        if(!validRepresentation(lengthened,count)||!boundedInterval(dt,segments,max_duration))
          return fallback(Status::INVALID_INPUT);
        std::vector<Eigen::Vector3d> points;
        for(double t=0;t<=lengthened.getTimeSum()+1e-4 && points.size()<=static_cast<size_t>(count);t+=dt)
          points.push_back(lengthened.evaluateDeBoorT(t));
        Eigen::MatrixXd q;UniformBspline::parameterizeToBspline(dt,points,requested,q);
        if(q.cols()!=count||!q.allFinite())return fallback(Status::INVALID_INPUT);
        check(UniformBspline(q,3,dt),"POST_REPARAM");
        checkpoint=UniformBspline(repair(q,dt),3,dt);
        cr=check(checkpoint,"POST_REPARAM_BOUNDARY_REPAIRED");
        have=cr.eligible()&&cr.robust;save(checkpoint,cr);
      }
      if(!have) {
        double scale=1;Validation last=initial;
        const std::vector<Eigen::Vector3d> ds={target.col(2),target.col(3),target.col(4),target.col(5)};
        for(int iteration=1;iteration<=8;++iteration) {
          double growth=std::max(1+tolerance,std::max(last.vmax/max_vel,std::sqrt(last.amax/max_acc)));
          double next=std::min(2.,scale*growth);if(!std::isfinite(next)||next<=scale)break;
          scale=next;double h=h0*scale;result.recovery_attempts=iteration;
          if(!boundedInterval(h,segments,max_duration))break;
          std::vector<Eigen::Vector3d> samples;
          for(int j=0;j<=segments;++j)samples.push_back(original.evaluateDeBoorT(j*h0));
          Eigen::MatrixXd proposal;UniformBspline::parameterizeToBspline(h,samples,ds,proposal);
          if(proposal.cols()!=count||!proposal.allFinite())break;
          UniformBspline trial(repair(proposal,h),3,h);
          last=check(trial,"RECOVERY_"+std::to_string(iteration));
          if(last.eligible()&&last.robust){checkpoint=trial;save(trial,last);have=true;break;}
          if(scale>=2.||!last.valid)break;
        }
      }
      if(!have)return fallback(Status::RECOVERY_EXHAUSTED);
      cr=check(checkpoint,"CHECKPOINT");
      if(!cr.eligible()||!cr.robust)return fallback(Status::FINAL_VALIDATION_FAILED);
      if(observe)observe("PRE_REFINE",checkpoint,cr);
      Eigen::MatrixXd q=checkpoint.getControlPoint();double dt=checkpoint.getTimeSum()/segments;
      if(!boundedInterval(dt,segments,max_duration))return fallback(Status::INVALID_INPUT);
      opt.ref_pts_.clear();double step=checkpoint.getTimeSum()/(q.cols()-3);
      for(double t=0;t<checkpoint.getTimeSum()+1e-4 && opt.ref_pts_.size()<=static_cast<size_t>(count);t+=step)
        opt.ref_pts_.push_back(checkpoint.evaluateDeBoorT(t));
      if(opt.ref_pts_.size()!=static_cast<size_t>(segments+1))return fallback(Status::INVALID_INPUT);
      Eigen::MatrixXd refined;
      result.refined=true;
      const bool safe=opt.BsplineOptimizeTrajRefine(q,dt,refined,&result.refine_solver);
      if(refined.rows()!=3||refined.cols()!=count||!refined.allFinite())return fallback(Status::INVALID_INPUT);
      UniformBspline candidate(refined,3,dt);auto rc=check(candidate,"POST_REFINE");
      if(!(safe&&rc.eligible()&&rc.robust))return fallback(Status::FINAL_VALIDATION_FAILED);
      auto accepted=finish(candidate,true,"FINAL_REFINE");
      if(accepted.success())return accepted;
      return fallback(Status::FINAL_VALIDATION_FAILED);
    } catch(const std::exception &) {
      // Candidate preparation/solver exceptions do not destroy the saved value.
      return fallback(Status::INVALID_INPUT);
    }

  }
};

// One recovery episode cannot spin indefinitely through FSM retries. A terminal
// recovery failure latches immediately; other planning failures get <=3 calls.
struct FixedTerminalRetryBudget {
  unsigned failures=0;
  bool blocked=false, fresh_state=false, hold_failed=false;
  void newGoal(){failures=0;blocked=false;fresh_state=false;hold_failed=false;}
  void holdResult(bool success){hold_failed=!success;if(!success)blocked=true;}
  void success(){failures=0;fresh_state=false;}
  void failure(bool terminal){fresh_state=true;if(terminal||++failures>=3)blocked=true;}
};
} // namespace ego_planner

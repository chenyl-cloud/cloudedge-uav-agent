# CloudEdge UAV Agent

## 1. 项目简介

本项目是面向无人机自主任务的端云协同 Agent 仿真系统。云端 Qwen 负责理解自然语言任务，本地 Agent 负责身份与权限检查、工具执行及完成验证，导航和飞行控制由已有 ROS/PX4 模块承担。

原工程已经在真实运行的 SITL 环境中完成以下闭环验收：

```text
自然语言任务 → Qwen → Master Agent → Slave Agent → Tool
→ 语义地标导航 → 动态 A* → EGO Planner → MAVROS / PX4
→ Gazebo Hospital 中实际运动 → 降落 / 解除武装 → Agent 完成验证
```

本仓库保存该工程的正式 Agent、六个 EGO package、Hospital integration 和医院场景。私有参考仓库的 A* 算法源码未重新分发；当前仓库使用独立实现的标准三维栅格 A*、地图查询和航点接口。原工程的 SITL 验收与本仓库整理后的离线检查分别记录：本仓库尚未在全新环境重装后重新进行完整 SITL 验收。

## 2. 系统架构

| 层级 | 职责 | 主要实现 |
| --- | --- | --- |
| 云端语言模型与 Agent | 任务理解、任务分解、工具选择 | Qwen、Master / Slave |
| 任务与安全执行 | UAV 身份、运动权限、进程与 motion lock、结果验证 | Agent contract、Tool、navigation executor |
| 导航规划 | 语义目标、静态栅格地图、动态 A*、航点接续、局部 B-spline | Hospital planner、WaypointManager、EGO |
| 飞行控制 | world/local 转换、唯一 setpoint 输出、起飞与降落 | integration、MAVROS、PX4 |
| 仿真环境 | 医院场景、无人机、深度相机与真实 world 位姿 | Gazebo Classic、AWS Hospital |

规划侧使用 Gazebo `world`；控制侧使用 MAVROS local ENU。坐标转换由现有 bridge 执行。Master/Slave 不直接替代飞行控制器。

## 3. 已验证功能与范围

原工程已验证自然语言任务分解与执行、UAV identity / motion permission 门禁、当前位姿查询、基础运动工具、Hospital 语义导航、动态 A*、EGO 局部规划、waypoint/handoff supervisor、PX4/MAVROS SITL、降落与解除武装确认，以及 Agent completion verification。

裂缝检测保留已验证的代码接口；本仓库不包含检测权重，因此安装源码不等于已经具备可用检测模型。

医院 V1 仅启用 `iris_0` 前往“内侧诊室”，安全目标为 `[4.05, 3.95, 1.0]`，单位为米、frame 为 `world`。航点 lookahead 为 `1.2 m`，实际 handoff 数由当前路线与 WaypointManager 计算；不固定为 6。任务完成以 route complete、最终到达、落地和 disarm 证据为准。

Tracking、Faster-LIO、真机部署、专门的多机协同和 continuous flight 不属于当前 V1 完成功能。代码中保留的旧工具名不能作为这些功能已验收的证据。

## 4. 验证环境

| 项目 | 原验证环境 / 当前本机记录 |
| --- | --- |
| 操作系统 | Ubuntu 20.04.6 LTS |
| ROS | Noetic |
| Gazebo | Classic 11，当前安装版本 11.15.1 |
| PX4 | v1.13.2，含 XTDrone 环境配置 |
| MAVROS | 1.20.1 |
| Agent Python | 3.10.21，环境名 `agent-env` |
| ROS/catkin 系统 Python | Ubuntu 提供的 Python 3.8.10 |

Python 依赖版本来自当前环境的安装元数据，不表示已经在一台干净机器上重新安装和验收。ROS 的系统 Python 与 Agent Python 必须分开使用，不能用 pip 安装一个同名包来替代 ROS。

## 5. 仓库结构

```text
agent/          正式 Master、Slave、Tool、控制与感知接口
ros_ws/src/     EGO 六个 package 与 ego_xtdrone_integration
simulation/     Hospital world、AWS 模型、目标配置与 Fuel 依赖清单
scripts/        环境配置、医院启动与外部资产清单入口
config/         路径、Qwen 配置模板；不保存真实凭据
tests/          独立三维栅格导航测试
third_party/    已保留的第三方来源和 LICENSE / NOTICE
requirements/  最小 Python 直接依赖清单
```

Agent 测试位于 `agent/tests/`，integration 测试位于相应 package 的 `test/`。build、devel、日志、bag 和模型缓存不提交。

## 6. 外部依赖及固定版本

PX4 与 XTDrone 不随仓库复制。以下 revision 由原验证工程的 Git 元数据核实，不使用最新分支代替。

| 依赖 | 来源 | 固定 commit | 本机分支 / 说明 |
| --- | --- | --- | --- |
| PX4 | [PX4/PX4-Autopilot](https://github.com/PX4/PX4-Autopilot) | `46a12a09bf11c8cbafc5ad905996645b4fe1a9df` | v1.13.2；本机分支名为 `xtdrone-integration-1_13_2`，不是上游分支名 |
| XTDrone | [robin-shaun/XTDrone](https://github.com/robin-shaun/XTDrone/tree/1_13_2) | `fa5419f5060fc40695a940328c32e8755e7f3c84` | `1_13_2` |
| PX4 Gazebo 子模块 | PX4 的 `Tools/sitl_gazebo` | `48440d7b5c78a21182415266334981f1163f4b2c` | 由 PX4 固定 commit 指定 |

仅 clone PX4 还不够：还需按 XTDrone 配置其 spawn launch、模型和 MAVLink 端口，并完成 Gazebo 构建。当前医院 launch 使用 `udp://:24540@localhost:34580`；对 `iris_0`，PX4 Offboard UDP 本地端口为 `34580`，远端端口为 `24540`。原验证 PX4 的该端口配置是本地修改，不能假设它包含在上面的官方 commit 中。

`iris_depth_camera` 来自固定 PX4 Gazebo 子模块；其引用的 `iris.sdf`、`depth_camera.sdf` 需要由对应 Gazebo 构建生成。不要用不带深度相机的 Iris 代替医院导航输入。

## 7. 安装与构建

### 7.1 获取本项目

仓库公开后，在用户选定的工作目录执行；公开地址由实际发布者提供，本项目当前不预设 GitHub 账号。

```bash
read -r -p '请输入本仓库公开 Git 地址：' CLOUDEDGE_REPO_URL
git clone "$CLOUDEDGE_REPO_URL" cloudedge-uav-agent
cd cloudedge-uav-agent
export REPO_ROOT="$PWD"
```

### 7.2 安装 ROS 与系统依赖

先按 [ROS Noetic 的 Ubuntu 安装说明](https://wiki.ros.org/noetic/Installation/Ubuntu)配置适用于 Ubuntu 20.04 的 ROS 软件源和签名。以下命令是用户安装步骤，本仓库启动脚本不会自动执行 sudo 安装：

```bash
sudo apt update
sudo apt install ros-noetic-desktop-full ros-noetic-mavros ros-noetic-mavros-extras \
  ros-noetic-gazebo-ros-pkgs ros-noetic-cv-bridge ros-noetic-tf \
  ros-noetic-topic-tools ros-noetic-message-generation ros-noetic-message-runtime \
  python3-rosdep python3-catkin-pkg python3-empy python3-rospkg \
  python3-numpy python3-yaml libeigen3-dev libpcl-dev libopencv-dev libssl-dev \
  build-essential cmake git xmlstarlet
sudo /opt/ros/noetic/lib/mavros/install_geographiclib_datasets.sh
```

若尚未初始化 rosdep，执行 `sudo rosdep init`，然后 `rosdep update`。已初始化的机器不要重复初始化。MAVROS GeographicLib 数据与 Fuel 模型是不同依赖，二者不能互相替代。

### 7.3 准备外部 PX4 与 XTDrone

以下示例使用新建的依赖目录，不覆盖已有验证工程：

```bash
mkdir -p "$HOME/uav_dependencies"
export PX4_ROOT="$HOME/uav_dependencies/PX4-Autopilot-XTDrone"
export XTDRONE_ROOT="$HOME/uav_dependencies/XTDrone"
git clone --branch v1.13.2 https://github.com/PX4/PX4-Autopilot.git "$PX4_ROOT"
git -C "$PX4_ROOT" checkout 46a12a09bf11c8cbafc5ad905996645b4fe1a9df
git -C "$PX4_ROOT" submodule update --init --recursive
git clone --branch 1_13_2 https://github.com/robin-shaun/XTDrone.git "$XTDRONE_ROOT"
git -C "$XTDRONE_ROOT" checkout fa5419f5060fc40695a940328c32e8755e7f3c84
```

按 [PX4 v1.13 开发环境说明](https://docs.px4.io/v1.13/en/dev_setup/dev_env_linux_ubuntu)准备编译依赖，按 XTDrone README 链接的官方文档完成 v1.13.2 配置。不要使用 Ubuntu 18.04 / ROS Melodic 专用安装脚本替代本项目环境。

本项目实际使用的 spawn 文件逐字来自该 XTDrone revision，可在新建 PX4 副本中安装：

```bash
cp "$XTDRONE_ROOT/sitl_config/launch/single_vehicle_spawn_xtd.launch" "$PX4_ROOT/launch/"
```

还必须确认 PX4 的 `ROMFS/px4fmu_common/init.d-posix/px4-rc.mavlink` 与本项目端口相符：`udp_offboard_port_local=$((34580+px4_instance))`、`udp_offboard_port_remote=$((24540+px4_instance))`。这里说明的是验证环境配置，不要求修改本项目的控制算法。其余 XTDrone 配置按对应版本文档操作，不把未知的新版本配置直接覆盖进去。

完成外部配置后，只构建、不启动模拟器：

```bash
cd "$PX4_ROOT"
DONT_RUN=1 make px4_sitl_default gazebo
cd "$REPO_ROOT"
```

检查至少存在 `launch/single_vehicle_spawn_xtd.launch`、`build/px4_sitl_default` 和 `Tools/sitl_gazebo/models/iris_depth_camera/iris_depth_camera.sdf`，以及生成的 Iris / depth camera SDF。

### 7.4 准备 Agent Python 环境

用户自行安装 Conda；本仓库不自动安装或改写 shell rc。若使用 Conda：

```bash
conda create -n agent-env python=3.10.21 pip
conda activate agent-env
# 原环境使用 CPU PyTorch；不需要本地 GPU 才能调用云端 Qwen。
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r "$REPO_ROOT/requirements/requirements.txt"
export AGENT_PYTHON="$(command -v python)"
```

`requirements/requirements.txt` 仅列正式代码的直接依赖和必要的视觉配套依赖，不导出完整 Conda 环境。它包括 LangChain/LangGraph、Qwen 的 OpenAI 兼容客户端、知识处理、数值计算和感知接口依赖，不包含 ROS 系统包或模型权重。版本取自当前 agent-env；新机器上的 wheel、系统库及 ROS Python 兼容性仍需检查。

也可用自行准备的 Python 3.10 环境，通过 `AGENT_PYTHON` 指定其可执行文件。没有显式解释器且没有激活 `agent-env` 时，入口会报错。

### 7.5 配置路径与 Qwen

```bash
mkdir -p "$HOME/.config/cloudedge-uav-agent"
cp "$REPO_ROOT/config/paths.env.example" "$HOME/.config/cloudedge-uav-agent/paths.env"
cp "$REPO_ROOT/config/qwen.env.example" "$HOME/.config/cloudedge-uav-agent/qwen.env"
chmod 600 "$HOME/.config/cloudedge-uav-agent/qwen.env"
```

编辑仓库外的 `paths.env`，填写外部 `PX4_ROOT`、`XTDRONE_ROOT` 和需要时的 `AGENT_PYTHON`，然后显式 `source`。脚本不会自动加载任意路径文件。

| 变量 | 含义 |
| --- | --- |
| `PX4_ROOT`、`XTDRONE_ROOT` | 外部依赖根目录，必须是用户实际安装目录 |
| `AGENT_PYTHON` | 显式 Agent 解释器；未设置时使用已激活 agent-env |
| `CLOUD_EDGE_ROS_WS` | 可选 workspace 覆盖；空值默认本仓库 `ros_ws` |
| `CLOUDEDGE_QWEN_ENV` | 可选 Qwen 配置文件覆盖；默认 `~/.config/cloudedge-uav-agent/qwen.env` |

编辑自己的 Qwen env，填入 `DASHSCOPE_API_KEY`、账户可用的 `DASHSCOPE_MODEL` 与相应 `DASHSCOPE_BASE_URL`。模板模型默认 `qwen3.8-27b`，空 base URL 使用官方兼容接口；模型与端点是否可用取决于用户账户。配置文件或 Key 缺失时，程序在 Agent 启动前报错，没有硬编码 credential fallback。不要提交真实 env 或 API Key，不在终端展示 Key。

### 7.6 准备模型资产

- **OWL-ViT**：代码使用 `google/owlvit-base-patch32`，模型来自 [Google 的官方模型页](https://huggingface.co/google/owlvit-base-patch32)。用户自行准备完整的处理器、配置和权重文件，放入 `agent/uav_control/owlvit-base-patch32/`。不要只复制一个权重文件。本仓库不下载或提交大权重。
- **YOLO 裂缝模型**：本地 `best.pt` 来源和再分发许可无法确认，不随仓库分发。用户自行提供适合裂缝类别、与当前 Ultralytics 接口兼容的权重，放入 `agent/uav_control/yolov8/best.pt`。通用 YOLO 权重不能直接作为已验证裂缝权重。

模型目录和权重格式已加入 `.gitignore`。只运行医院导航时不加载上述检测模型；缺少模型时不要调用相应检测工具。

### 7.7 准备 Hospital 外部资产

`simulation/hospital/` 已包含 AWS Hospital world、该 world 使用的 AWS 自有模型及原有 LICENSE/NOTICE。其他 Fuel 模型不重新分发。依赖名称保存在 `simulation/hospital/fuel_models.txt`，共 43 项。

```bash
bash scripts/fetch_hospital_assets.sh --list
```

该脚本只输出名称和来源入口。逐模型 revision、许可和下载校验尚未配置，`--fetch` 会拒绝下载并退出，不是已完成的自动下载器。

用户需逐项确认来源、版本和使用许可，自行将完整模型目录准备在 `simulation/hospital/fuel_models/<模型名>/`，至少包含 `model.config`、SDF 和其引用资源。启动脚本缺少任何一个依赖就退出。不要把所有 Fuel 模型视为受 AWS Hospital 的许可证统一覆盖。

### 7.8 构建本仓库 ROS workspace

在未激活 Agent Conda 环境的系统终端构建。以下命令只构建，不运行节点：

```bash
cd "$REPO_ROOT/ros_ws"
source /opt/ros/noetic/setup.bash
rosdep install --from-paths src --ignore-src --rosdistro noetic -r -y
catkin_make -DPYTHON_EXECUTABLE=/usr/bin/python3 -DCMAKE_BUILD_TYPE=Release -j2 -l2
source devel/setup.bash
```

本仓库直接保留六个 EGO package 的当前源码，不再获取 upstream 或应用 patch。构建生成的 build/devel 不进入 Git。当前整理轮没有重新构建或从零验收；若发生编译错误，应保留错误信息并核对系统依赖，不通过替换 planner 源码规避。

## 8. 运行流程

以下为配置与构建完成后的用户操作，本次整理没有执行这些启动或飞行命令。

### 第一步：环境准备

每个参与运行的终端进入仓库根目录：

```bash
source "$HOME/.config/cloudedge-uav-agent/paths.env"
source scripts/setup_env.sh --simulation
```

此脚本仅配置 ROS、workspace、PX4 与模型路径，不启动进程、不修改用户 shell rc。缺少配置或构建目录时明确退出，不回退到旧工作空间。

### 第二步：启动 Hospital / PX4 / MAVROS

```bash
bash scripts/launch_hospital.sh hospital_depth
```

这个正式入口启动医院、带深度相机的 `iris_0`、PX4 SITL 和 MAVROS，不自动启动导航或 ARM。当前 spawn 约为 `(4.0, -3.0, 0.35)`；地面实际 world z 与导航规划高度 `1.0 m` 是不同概念。

在 disarmed SITL 中确认 MAVROS connected、深度图像存在，以及 PX4 `COM_RCL_EXCEPT=4`。可在 PX4 SITL 控制台用 `param show COM_RCL_EXCEPT` 读取；值不符时需由用户在该 SITL 中完成参数配置。executor 只读取此参数，不自动设置，值不符会拒绝任务。不要把该 SITL 设置用于真机。

### 第三步：启动 Agent

在另一个终端加载相同路径与 simulation 环境，激活 `agent-env` 或设置 `AGENT_PYTHON`，然后：

```bash
bash agent/run_agent_test.sh
```

该入口保留 Master 和三个常驻 Slave 的原行为。本 V1 的医院导航只支持 0 号无人机；没有对其他 Slave 分配医院任务不代表多机导航完成。

不要同时启动 `agent/start_agent_demo.sh`、通信控制脚本、hover/position controller 或第二套导航 launch。它们可能占用同一 motion lock 或发布同一 MAVROS setpoint，preflight 会拒绝竞争控制者。原 `start_agent_demo.sh` 是三机 GUI 演示入口，使用 `agent/model/multi_vehicle.launch`，不是 Hospital 单机入口。

### 第四步：输入自然语言任务

在 Master 的“请输入集群任务”提示处输入：

> 让0号无人机前往内侧诊室。只执行完成该导航任务所必需的操作，不要先执行悬停或其他无关运动。

公开 `navigate_to_landmark` 不是 dry-run：授权后会调用真实 SITL navigation executor，自行获取 world 位姿、动态规划、起飞、执行航点、降落及验证结果。LLM 不提供起点坐标。

不要手动再启动 ground truth source 或 EGO launch。executor 拥有只读 world source，并使用已有 Minimal launch；motion lock 在 preflight/planning 期间由 executor 持有，启动导航前交给 lifecycle gate。规划使用真实 x/y 和合法高度投影，handoff 上限由真实 WaypointManager 输出计算。

## 9. 完成证据与退出

导航成功必须同时具有 route complete、各实际 leg 的 ARRIVED、最终误差满足到达标准、AUTO.LAND 接受、ON_GROUND、armed=false，并通过 Agent motion receipt 与最终任务验证。`mode_sent=true`、单独一条轨迹或 Tool 返回文字不能作为完成依据。

任务目录默认位于 `/tmp/agent_master_hospital_nav/`，包含本次 route、导航结果和进程日志。executor 验证成功后返回 `HANDOFF_ROUTE_COMPLETED_AND_LANDED`，并清理自己启动的 world source 和导航进程；不要在验收前删除任务目录。

任务已结束并确认落地/disarm 后，在 Master 输入 `exit` 结束 Agent session，再结束医院仿真终端。`agent/stop_agent_demo.sh` 仅针对原 GUI demo 的运行归属，不是所有医院进程的通用停止器。

## 10. 验证结果与离线检查

原验证工程已完成“自然语言 → Qwen → Agent → A* → EGO → PX4 → Hospital → landing/disarm → completion success”的真实 SITL 闭环。这里的真实指实际运行仿真中的动力学与飞控，不代表真机飞行。

整理后的仓库已完成 169 项离线测试，涵盖 Agent canonical、hover、navigation Tool/executor、动态 A*、航点、bridge、supervisor 和路径配置；测试不调用真实 Qwen 或启动飞行。当前目录布局及独立 A* 的离线通过不替代新目录端到端验收。

可先运行不依赖 ROS 的路径配置与栅格规划测试：

```bash
PYTHONDONTWRITEBYTECODE=1 python agent/tests/test_project_config.py
PYTHONDONTWRITEBYTECODE=1 python tests/test_grid_navigation.py
```

其他 Agent/integration 测试需要 Agent 依赖和 ROS/generated message 环境；使用已构建 workspace 的环境，不从未知工作空间借用消息或 planner。

## 11. 已知限制

- 主要验证平台为 Ubuntu 20.04 / ROS Noetic / Gazebo Classic；未声明其他 ROS、Gazebo 或 PX4 版本可直接兼容。
- Fuel 资产需外部准备，逐模型 revision 和许可未完成锁定，获取脚本继续拒绝不确定的下载。
- YOLO 与 OWL-ViT 权重不随仓库分发；检测接口与模型可用性是两项条件。
- 云端模型、网络连接和账户权限由用户配置；无本地 Qwen 权重。
- 原 PX4 有明确的 XTDrone/端口配置，官方 commit 不包含所有本地环境改动；不能仅 clone 后直接按默认端口启动。
- 当前 Hospital 正式目标仅为内侧诊室，不支持任意地标、任意机号、返航、专门的多机协同或 continuous flight。
- Tracking、Faster-LIO 和真机部署仍属后续工作。
- 仓库没有复制本机 build/devel，安装者必须自行构建。当前不宣称从零重装已完成验收。

## 12. 第三方来源与发布范围

| 内容 | 来源与处理 |
| --- | --- |
| Hospital world / AWS 模型 | [AWS Hospital World](https://github.com/aws-robotics/aws-robomaker-hospital-world)，既有 bundle 记录 revision `7161eb8`；LICENSE/NOTICE 保存在场景目录及 `third_party/hospital/` |
| Fuel 模型 | world 的外部模型依赖；不复制，不将 AWS 声明扩展至这些模型 |
| PX4 | 官方 v1.13.2 及固定 Gazebo 子模块，外部安装，遵循上游声明 |
| XTDrone | 官方 `1_13_2` revision，外部安装，遵循上游声明 |
| EGO Planner | 来源为 [ZJU-FAST-Lab/ego-planner](https://github.com/ZJU-FAST-Lab/ego-planner)，上游整体许可证为 GPL-3.0；完整上游 LICENSE 保存在 `third_party/ego-planner/LICENSE`。本仓库保留本项目实际使用并修改后的六个 package 源码快照及原有版权声明 |
| 三维栅格 A* | 本仓库独立实现；未重新分发无明确 LICENSE 的私有 A* 原实现 |
| OWL-ViT、YOLO | 只保留接口，模型来源和适用条款由用户确认，不重新分发本地权重 |

`quadrotor_msgs` 的 `package.xml` 标注 BSD；其余五个 EGO package 的上游 `package.xml` 现存 `TODO` 许可证字段保持原样，不改写这些字段。源文件中已有的 LGPL/BSD 等声明继续保留。上述第三方许可证说明不为整个 CloudEdge UAV Agent 仓库新增总许可证，也不将 AWS Hospital 的 LICENSE 扩展至 EGO 或 Agent。

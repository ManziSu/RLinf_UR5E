#! /bin/bash

# 清理脚本：确保没有遗留的 RTDE 连接
echo "==> 清理旧的进程..."
pkill -9 -f "collect_real_data" 2>/dev/null
pkill -9 -f "collect_data.sh" 2>/dev/null
pkill -9 -f "UR5eController" 2>/dev/null
pkill -9 -f "DataCollector" 2>/dev/null
sleep 2

# 检查并显示剩余进程
REMAINING=$(ps aux | grep -E "(collect_real_data|UR5eController|DataCollector)" | grep -v grep | wc -l)
if [ "$REMAINING" -gt 0 ]; then
    echo "警告: 仍有进程在运行:"
    ps aux | grep -E "(collect_real_data|UR5eController|DataCollector)" | grep -v grep
    echo ""
    read -p "是否继续? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

echo "==> 启动数据采集..."
echo ""

export EMBODIED_PATH="$( cd "$(dirname "${BASH_SOURCE[0]}" )" && pwd )"
export REPO_PATH=$(dirname $(dirname "$EMBODIED_PATH"))
export SRC_FILE="${EMBODIED_PATH}/collect_real_data.py"

export PYTHONPATH=${REPO_PATH}:$PYTHONPATH
export HYDRA_FULL_ERROR=1

if [ -z "$1" ]; then
    CONFIG_NAME="realworld_collect_data"
else
    CONFIG_NAME=$1
fi

echo "使用 Python: $(which python)"
echo "配置文件: ${CONFIG_NAME}"
echo ""

LOG_DIR="${REPO_PATH}/logs/collect_data/$(date +'%Y%m%d-%H:%M:%S')"
MEGA_LOG_FILE="${LOG_DIR}/run_embodiment.log"
mkdir -p "${LOG_DIR}"

CMD="python -u ${SRC_FILE} --config-path ${EMBODIED_PATH}/config/ --config-name ${CONFIG_NAME} runner.logger.log_path=${LOG_DIR}"
echo ${CMD} > ${MEGA_LOG_FILE}

# 使用 script 命令创建伪终端，确保键盘输入正常显示
script -q -c "${CMD}" -a -f ${MEGA_LOG_FILE}

# 脚本结束后清理
echo ""
echo "==> 数据采集结束，清理进程..."
pkill -9 -f "collect_real_data" 2>/dev/null
sleep 1
echo "完成！"

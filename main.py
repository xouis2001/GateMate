# ★★★ 必须在 import numpy/sklearn 之前！解决 Windows 线程冲突 ★★★
import os

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'

import sys
import logging
import argparse
from datetime import datetime
from config import load_config
from pipeline import run_batch

VERSION = "1.0.0"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def get_app_dir():
    """获取应用程序所在目录（兼容 PyInstaller 打包后的 EXE）"""
    if getattr(sys, 'frozen', False):
        return os.path.dirname(sys.executable)
    else:
        return os.path.dirname(os.path.abspath(__file__))


def find_config_path(config_arg=None):
    """查找 config.yaml 路径，兼容各种运行方式"""
    if config_arg and os.path.exists(config_arg):
        return os.path.abspath(config_arg)

    cwd_config = os.path.join(os.getcwd(), 'config.yaml')
    if os.path.exists(cwd_config):
        return cwd_config

    app_config = os.path.join(get_app_dir(), 'config.yaml')
    if os.path.exists(app_config):
        return app_config

    return None


def interactive_mode():
    """交互式引导模式：适合双击 EXE 运行的用户"""
    print("\n" + "=" * 60)
    print(f"  🚪 GateMate v{VERSION}")
    print("  客观阈值流式分析工具 - 交互式引导")
    print("=" * 60)

    # 输入目录
    print("\n📂 请输入包含 FCS 文件的文件夹路径：")
    print("   (可以直接从资源管理器地址栏复制粘贴)")
    print("   示例: C:\\Users\\Desktop\\my_fcs_data")
    input_dir = input("\n   👉 输入路径: ").strip().strip('"').strip("'")

    if not input_dir:
        print("❌ 未输入路径，程序退出。")
        sys.exit(0)

    if not os.path.isdir(input_dir):
        print(f"❌ 路径不存在: {input_dir}")
        sys.exit(1)

    # 寻优次数
    print("\n⚙️  请输入 Optuna 寻优次数 (直接回车使用默认值 50)：")
    print("   快速测试: 10 ~ 20")
    print("   正式分析: 50 ~ 100")
    trials_input = input("   👉 寻优次数 [50]: ").strip()
    trials = int(trials_input) if trials_input.isdigit() and int(trials_input) > 0 else 50

    # 单细胞门
    print("\n🚪 是否启用单细胞门 (排除双联体)？ [Y/n]：")
    singlet_input = input("   👉 启用单细胞门 [Y]: ").strip().lower()
    singlet_enabled = singlet_input not in ['n', 'no', '否']

    # ★ Step 8 新增: 对照样本询问
    print("\n🧪 是否提供阴性对照样本 (Unstained/Isotype/FMO)？ [y/N]：")
    ctrl_input = input("   👉 提供对照 [N]: ").strip().lower()
    ctrl_enabled = ctrl_input in ['y', 'yes', '是']
    ctrl_dir = ''
    ctrl_mode = 'shared'

    if ctrl_enabled:
        print("   请输入对照样本文件夹路径：")
        ctrl_dir = input("   👉 对照路径: ").strip().strip('"').strip("'")
        if not os.path.isdir(ctrl_dir):
            print(f"   ⚠️ 路径不存在: {ctrl_dir}，将忽略对照样本。")
            ctrl_enabled = False
            ctrl_dir = ''

        print("\n   对照模式：")
        print("   1) 共用对照 - 所有实验文件共用同一组对照 (默认)")
        print("   2) 配对对照 - 按文件名自动匹配 (实验.fcs ↔ 对照.fcs)")
        mode_input = input("   👉 选择模式 [1]: ").strip()
        ctrl_mode = 'paired' if mode_input == '2' else 'shared'

    # 输出目录 (默认在输入目录下)
    output_dir = os.path.join(input_dir, "auto_gating_results")

    return input_dir, output_dir, trials, singlet_enabled, ctrl_enabled, ctrl_dir, ctrl_mode


def setup_logging(output_dir, cfg):
    """初始化双通道日志系统：控制台 + 文件"""
    log_cfg = cfg.get('logging', {})
    level_name = log_cfg.get('level', 'INFO')
    level = getattr(logging, level_name.upper(), logging.INFO)

    file_fmt = logging.Formatter(
        '%(asctime)s | %(levelname)-8s | %(name)-12s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    console_fmt = logging.Formatter('%(levelname)-8s | %(message)s')

    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    root_logger.handlers.clear()

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(console_fmt)
    root_logger.addHandler(console_handler)

    if log_cfg.get('save_to_file', True):
        log_filename = log_cfg.get('log_filename', 'gating_run.log')
        log_path = os.path.join(output_dir, log_filename)
        os.makedirs(output_dir, exist_ok=True)
        file_handler = logging.FileHandler(log_path, mode='a', encoding='utf-8')
        file_handler.setLevel(level)
        file_handler.setFormatter(file_fmt)
        root_logger.addHandler(file_handler)

    return logging.getLogger('FACS')


def main():
    # ====== 命令行参数解析 ======
    parser = argparse.ArgumentParser(
        description=f"🚪 GateMate v{VERSION}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  交互式模式 (直接双击运行或无参数):
    python main.py

  命令行模式:
    python main.py -i "C:\\data\\fcs_files"
    python main.py -i "C:\\data" -o "C:\\results" --trials 100
    python main.py -i "C:\\data" --control "C:\\data\\unstained"
    python main.py -i "C:\\data" --debug
        """
    )
    parser.add_argument("-i", "--input", help="包含 FCS 文件的输入文件夹路径")
    parser.add_argument("-o", "--output", help="结果输出文件夹路径 (默认: 输入目录/auto_gating_results)")
    parser.add_argument("-c", "--config", default="config.yaml", help="YAML 配置文件路径")
    parser.add_argument("--control", help="对照样本文件夹路径 (Unstained/Isotype/FMO)")
    parser.add_argument("--control-mode", choices=['shared', 'paired'], default='shared', help="对照模式: shared(共用) 或 paired(配对)")
    parser.add_argument("--trials", type=int, help="覆盖 Optuna 寻优次数")
    parser.add_argument("--debug", action="store_true", help="启用 DEBUG 模式，输出最详细信息")
    parser.add_argument("-v", "--version", action="version", version=f"GateMate v{VERSION}")
    args = parser.parse_args()

    # ====== 交互式 or 命令行 ======
    if not args.input:
        input_dir, output_dir, trials, singlet_enabled, ctrl_enabled, ctrl_dir, ctrl_mode = interactive_mode()
        cfg = load_config(find_config_path())
        cfg['core_settings']['n_trials'] = trials
        cfg['singlet_gate']['enabled'] = singlet_enabled
        if ctrl_enabled and ctrl_dir:
            cfg['control']['enabled'] = True
            cfg['control']['folder'] = os.path.abspath(ctrl_dir)
            cfg['control']['mode'] = ctrl_mode
    else:
        input_dir = os.path.abspath(args.input)
        output_dir = args.output if args.output else os.path.join(input_dir, "auto_gating_results")
        cfg = load_config(find_config_path(args.config))
        if args.trials:
            cfg['core_settings']['n_trials'] = args.trials
        if args.control:
            cfg['control']['enabled'] = True
            cfg['control']['folder'] = os.path.abspath(args.control)
            cfg['control']['mode'] = args.control_mode

    if args.debug:
        cfg['logging']['level'] = 'DEBUG'

    os.makedirs(output_dir, exist_ok=True)

    # ====== 初始化日志 ======
    logger = setup_logging(output_dir, cfg)

    # ====== 启动横幅 ======
    logger.info("=" * 60)
    logger.info(f"🚪  GateMate v{VERSION}")
    logger.info("=" * 60)
    logger.info(f"📂 输入目录: {input_dir}")
    logger.info(f"📁 输出目录: {output_dir}")
    logger.info(f"⚙️  寻优次数: {cfg['core_settings']['n_trials']}")
    logger.info(f"🚪 单细胞门: {'启用' if cfg['singlet_gate']['enabled'] else '禁用'}")
    logger.info(f"📊 马氏距离置信度: {cfg['core_settings']['mahal_confidence']}")

    control_cfg = cfg.get('control', {})
    if control_cfg.get('enabled', False) and control_cfg.get('folder'):
        logger.info(f"🧪 对照样本: 启用 | 模式: {control_cfg.get('mode', 'shared')} | 路径: {control_cfg['folder']}")
        logger.info(f"📏 阈值方法: {control_cfg.get('threshold_method', 'fpr').upper()}")
        if control_cfg.get('sensitivity_scan', True):
            logger.info(f"📈 敏感性扫描: 启用 (P{control_cfg.get('sensitivity_range', [95, 99.9])[0]}~P{control_cfg.get('sensitivity_range', [95, 99.9])[1]})")
    else:
        logger.info(f"🧪 对照样本: 禁用 (将使用 GMM 自动阈值)")

    config_path = find_config_path(args.config if args.input else None)
    if config_path:
        logger.info(f"⚙️  配置文件: {config_path}")
    else:
        logger.info("⚙️  配置文件: 未找到，使用默认配置")

    logger.info(f"🕐 启动时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 60)

    # ====== 运行 ======
    start_time = datetime.now()
    try:
        run_batch(input_dir, output_dir, cfg)
    except KeyboardInterrupt:
        logger.warning("⚠️ 用户手动中断")
    except Exception as e:
        logger.error(f"❌ 流水线发生严重错误: {e}", exc_info=True)

    # ====== 结束统计 ======
    elapsed = (datetime.now() - start_time).total_seconds()
    logger.info("=" * 60)
    logger.info(f"🕐 总耗时: {elapsed:.1f} 秒 ({elapsed / 60:.1f} 分钟)")
    logger.info(f"📁 结果目录: {output_dir}")
    logger.info("=" * 60)

    # ====== 交互模式下等待用户确认后退出 ======
    if not args.input:
        input("\n按 Enter 键退出...")


if __name__ == "__main__":
    main()

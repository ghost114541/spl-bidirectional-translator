"""Third-party interpreter execution and observed assignment trace; no repairs."""
import sys,os,json,subprocess,time,io,contextlib,signal,traceback,resource,math
from pathlib import Path
ROOT=Path(__file__).resolve().parent
# 本文件依赖 Linux 的 resource/SIGALRM，应在已交付的 Linux/WSL 环境运行。
# observe 输入完整 SPL 字符串，返回语法状态、执行状态、stdout、错误和赋值轨迹。
# 使用 bundled shakespearelang 的实际对象逐步执行，不是用 Python 算出最终值冒充。
def observe(source):
    from shakespearelang import Shakespeare
    from shakespearelang._operation import Assignment
    r=dict(syntax=False,success=False,stdout='',stderr='',trace=[],returncode=1)
    buf=io.StringIO(); start=time.monotonic()
    # 进程内4秒墙钟定时器防止解释器死循环；finally 总会取消定时器。
    def alarm(*_): raise TimeoutError('Interpreter time limit')
    signal.signal(signal.SIGALRM,alarm); signal.setitimer(signal.ITIMER_REAL,4)
    try:
        p=Shakespeare(source); r['syntax']=True
        with contextlib.redirect_stdout(buf):
            while not p.play_over():
                # 先实际 step_forward，再读取本次 Assignment 对听者造成的状态。
                # trace 包括初次 SET 和每次更新，可区分同结果但过程不同的程序。
                o=p.play.operations[p.current_position]; p.step_forward()
                if isinstance(o,Assignment):
                    listener=p.state.character_opposite(o.character)
                    r['trace'].append(p.state.character_by_name(listener).value)
        r.update(success=True,returncode=0)
    except Exception: r['stderr']=traceback.format_exc()
    finally: signal.setitimer(signal.ITIMER_REAL,0); r['stdout']=buf.getvalue(); r['seconds']=time.monotonic()-start
    return r
# 工作进程地址空间上限1 GiB；是资源保护，不是完整安全沙箱。
def pool_init():
    resource.setrlimit(resource.RLIMIT_AS,(1024**3,1024**3))
# 离线标签核验：输入含 english/spl/ir/key 的一行，返回 key 与真实 execution。
# 同时比对静态 IR、完整轨迹和输出；标签生成器也可能有 bug，必须独立执行核验。
# 只用于准备数据，不参与神经解码，也不为模型错误恢复答案。
def validate_label(row):
    from common import trajectory
    from scope import english_ir,spl_ir
    # Raise the per-worker cumulative soft CPU ceiling for each bounded job.
    used=resource.getrusage(resource.RUSAGE_SELF); resource.setrlimit(resource.RLIMIT_CPU,(math.ceil(used.ru_utime+used.ru_stime)+5,resource.RLIM_INFINITY))
    assert english_ir(row['english'])==row['ir'],row
    assert spl_ir(row['spl'])==row['ir'],row
    ex=observe(row['spl']); states=trajectory(row['ir'])
    assert ex['success'] and ex['stdout']==str(states[-1]) and ex['trace']==states,(row,ex)
    return dict(key=row['key'],execution=ex)
# 公共执行入口：把 SPL 通过 stdin 交给独立 Python 工作进程，返回结果字典。
# 子进程隔离解释器异常，设置 bundled 依赖路径，外层6秒 timeout 防止工作进程卡死。
# 内层还限 CPU 5秒/内存；这些措施不会改变翻译内容。
def execute(source):
    try:
        p=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker'],input=source,text=True,capture_output=True,timeout=6,env={**os.environ,'PYTHONPATH':str(ROOT/'tools_packages')+os.pathsep+os.environ.get('PYTHONPATH','')})
        # 工作进程 stdout 应是 JSON；程序本身的打印已被 observe 捕获进 JSON 字段。
        # 若崩溃/资源限制导致没有 JSON，保留原始输出与错误，报告失败，不伪造成功。
        try: r=json.loads(p.stdout)
        except json.JSONDecodeError: return dict(syntax=False,success=False,stdout='',worker_stdout=p.stdout,stderr=p.stderr or 'Worker did not return JSON',trace=[],returncode=p.returncode)
        r['returncode']=p.returncode; return r
    except subprocess.TimeoutExpired as e: return dict(syntax=False,success=False,stdout='',stderr='Process timeout',trace=[],returncode=None,timed_out=True)
    except Exception as e: return dict(syntax=False,success=False,stdout='',stderr=str(e),trace=[],returncode=None,launch_error=True)
# --worker 是内部协议：读取 stdin，设置资源上限，打印执行记录并以执行状态退出。
# 普通入口则从文件读 SPL，再走相同子进程路径。
if __name__=='__main__':
    if '--worker' in sys.argv:
        pool_init(); resource.setrlimit(resource.RLIMIT_CPU,(5,5)); r=observe(sys.stdin.read()); print(json.dumps(r)); sys.exit(r['returncode'])
    r=execute(Path(sys.argv[1]).read_text()); print(json.dumps(r,indent=2)); sys.exit(0 if r['success'] else 1)

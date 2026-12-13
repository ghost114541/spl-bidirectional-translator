import sys,platform,subprocess,importlib.metadata
from common import configure,save
keras,tf=configure()
packages={name:importlib.metadata.version(name) for name in ['keras','tensorflow','numpy','shakespearelang','TatSu']}
gpu=tf.config.list_physical_devices('GPU')
r=dict(python=sys.version,platform=platform.platform(),executable=sys.executable,packages=packages,gpu=[str(x) for x in gpu],details=[tf.config.experimental.get_device_details(x) for x in gpu],nvidia_smi=subprocess.run(['nvidia-smi'],capture_output=True,text=True).stdout)
save('logs/environment.json',r); print(r)
assert gpu,'Refusing long CPU-only training; repair runtime first'

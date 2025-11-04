# save as runtime_monitor.py
import importlib
import sys
from importlib.abc import MetaPathFinder
from importlib.util import find_spec

class DependencyTracker(MetaPathFinder):
    def __init__(self):
        self.loaded_modules = set()
        sys.meta_path.insert(0, self)
    
    def find_spec(self, fullname, path, target=None):
        self.loaded_modules.add(fullname.split('.')[0])
        return None

# 启动监控
tracker = DependencyTracker()

# 执行项目主程序
import Twitter15  # 替换为实际入口文件

# ... 其他业务代码 ...

# 生成报告
print("实际运行时加载的依赖:", tracker.loaded_modules)
# 在监控脚本中添加动态导入捕获
import inspect

def track_dynamic_imports(frame, event, arg):
    if event == "call" and frame.f_code.co_name == "__import__":
        module_name = frame.f_code.co_varnames[0]
        tracker.loaded_modules.add(module_name)

sys.settrace(track_dynamic_imports)
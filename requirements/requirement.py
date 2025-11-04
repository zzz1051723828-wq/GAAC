# save as dependency_scanner.py
import ast
import os
import sys

def scan_imports(project_path):
    std_lib_modules = sys.stdlib_module_names
    third_party = set()
    
    for root, _, files in os.walk(project_path):
        for file in files:
            if file.endswith(".py"):
                file_path = os.path.join(root, file)
                with open(file_path, "r", encoding="utf-8") as f:
                    tree = ast.parse(f.read(), filename=file_path)
                    for node in ast.walk(tree):
                        if isinstance(node, ast.Import):
                            for alias in node.names:
                                module = alias.name.split('.')[0]
                                if module not in std_lib_modules:
                                    third_party.add(module)
                        elif isinstance(node, ast.ImportFrom):
                            module = node.module.split('.')[0] if node.module else ""
                            if module and module not in std_lib_modules:
                                third_party.add(module)
    return sorted(third_party)

if __name__ == "__main__":
    project_dir = input("请输入项目根目录路径: ")
    dependencies = scan_imports(project_dir)
    print("检测到的第三方依赖:", dependencies)
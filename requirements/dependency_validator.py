import pkg_resources

def validate_dependencies(required, installed):
    missing = []
    extra = []
    
    req_set = {pkg.key for pkg in required}
    installed_set = {pkg.key for pkg in installed}
    
    missing = req_set - installed_set
    extra = installed_set - req_set
    
    return {
        "missing": sorted(missing),
        "extra": sorted(extra)
    }

# 使用示例
if __name__ == "__main__":
    # 读取静态分析结果
    with open("dependencies.txt") as f:
        required = [line.strip() for line in f]
    
    # 读取已安装包
    installed = [dist for dist in pkg_resources.working_set]
    
    result = validate_dependencies(required, installed)
    print("缺失依赖:", result["missing"])
    print("冗余依赖:", result["extra"])


import pkg_resources

def get_version(package):
    try:
        return pkg_resources.get_distribution(package).version
    except pkg_resources.DistributionNotFound:
        return "latest"

with open("requirements.txt", "w") as f:
    for package in sorted(required_packages):
        f.write(f"{package}=={get_version(package)}\n")
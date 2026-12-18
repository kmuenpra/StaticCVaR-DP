from setuptools import setup, find_packages

with open('README.md') as f:
    readme = f.read()

with open('LICENSE') as f:
    license = f.read()

setup(
    name='StaticCVaR-DP',
    version='0.1.0',
    description='Solving Static CVaR MDPs using Dynamic Programming',
    long_description=readme,
    long_description_content_type='text/markdown',
    author='Aneri Muni, Vincent Taboga',
    author_email='aneri.muni@gmail.com',
    url='https://github.com/amuni3/StaticCVaR-DP',
    license=license,
    packages=find_packages()
)

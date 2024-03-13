from setuptools import find_packages
from setuptools import setup

REQUIRED_PACKAGES = [
    'tensorflow>=2.4.0',
    'librosa>=0.8.0',
    'scipy>=1.6.0',
    'numpy>=1.19.0',
    'scikit-learn>=0.24.0',
    'google-cloud-storage>=1.42.0'
]

setup(
    name='fusion-frame-ai',
    version='0.1',
    install_requires=REQUIRED_PACKAGES,
    packages=find_packages(),
    include_package_data=True,
    description='Fusion Frame AI - Speech Recognition Training for Vertex AI'
)
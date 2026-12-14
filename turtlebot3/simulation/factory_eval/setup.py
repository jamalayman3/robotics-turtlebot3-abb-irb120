from setuptools import find_packages, setup

package_name = 'factory_eval'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='jamal',
    maintainer_email='jamal@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'report_capture = factory_eval.report_capture:main',
            'coverage_mapper = factory_eval.coverage_mapper:main',
            'mapping_monitor = factory_eval.mapping_monitor:main',
        ],
    },
)

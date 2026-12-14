from setuptools import find_packages, setup

package_name = 'factory_perception'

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
            'obstacle_extruder = factory_perception.obstacle_extruder:main',
            'rack_aligner = factory_perception.rack_aligner:main',
            'lidar_detector = factory_perception.lidar_detector:main',
            'map_trinary = factory_perception.map_trinary:main',
            'scan_filler = factory_perception.scan_filler:main',
        ],
    },
)

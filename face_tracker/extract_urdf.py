"""Extract the kinematic chain of the SO-101 arm from its URDF into data/so101.json.

The URDF (TheRobotStudio/SO-ARM100, Simulation/SO101/so101_new_calib.urdf) is
the source of truth for link geometry and joint limits.  The arm chain is
base_link -> shoulder_pan -> shoulder_lift -> elbow_flex -> wrist_flex ->
wrist_roll -> gripper_link; the fixed gripper_frame_joint gives the tool
frame where the phone holder is mounted.

    python extract_urdf.py ../data/so101_new_calib.urdf data/so101.json
"""

import json
import sys
import xml.etree.ElementTree as ET

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
TOOL_JOINT = "gripper_frame_joint"

# The URDF lists 10 rad/s for every servo, which is a placeholder.  The
# Feetech STS3215 reaches about 7 rad/s with no load; with the phone and the
# arm's own weight a conservative 3 rad/s (172 deg/s) is used as the default
# command limit.  It is a parameter of the tracker, not a property of the URDF.
DEFAULT_MAX_VELOCITY = 3.0


def floats(text):
    return [float(x) for x in text.split()]


def main(urdf_path, out_path):
    root = ET.parse(urdf_path).getroot()
    joints = {j.get("name"): j for j in root.findall("joint")}
    chain = []
    for name in ARM_JOINTS:
        j = joints[name]
        lim = j.find("limit")
        chain.append(dict(
            name=name, parent=j.find("parent").get("link"), child=j.find("child").get("link"),
            xyz=floats(j.find("origin").get("xyz")), rpy=floats(j.find("origin").get("rpy")),
            axis=floats(j.find("axis").get("xyz")),
            lower=float(lim.get("lower")), upper=float(lim.get("upper")),
            urdf_velocity=float(lim.get("velocity")), max_velocity=DEFAULT_MAX_VELOCITY,
        ))
    tool = joints[TOOL_JOINT]
    data = dict(
        source=urdf_path.replace("\\", "/"), robot=root.get("name"),
        joints=chain,
        tool=dict(parent=tool.find("parent").get("link"), xyz=floats(tool.find("origin").get("xyz")),
                  rpy=floats(tool.find("origin").get("rpy"))),
        # Phone camera relative to the tool frame: the phone is clamped where
        # the gripper jaws would close, its back camera looks along the tool's
        # +z direction (the gripper's approach direction, away from the
        # wrist), 2 cm in front of the jaw tips.  Camera frame = x right in
        # the image, y down, z = optical axis.
        camera=dict(xyz=[0.0, 0.0, 0.02], rpy=[0.0, 0.0, 0.0],
                    hfov_deg=70.0, vfov_deg=55.0, width=1920, height=1080),
    )
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"wrote {out_path}: {len(chain)} arm joints + tool frame")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

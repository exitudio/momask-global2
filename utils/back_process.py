from utils.skeleton import Skeleton
from utils.quaternion import *
from utils.motion_process import t2m_kinematic_chain, t2m_raw_offsets

import torch
import os
import numpy as np

# device selection
# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# device_str = 'cuda' if torch.cuda.is_available() else 'cpu'

# keep raw offsets as CPU tensors because Skeleton.__init__ uses offset.numpy()
n_raw_offsets = torch.from_numpy(t2m_raw_offsets).float()
kinematic_chain = t2m_kinematic_chain
l_idx1, l_idx2 = 5, 8
face_joint_indx = [2, 1, 17, 16]

# example_data = np.load(os.path.join("dataset/HumanML3D/new_joints", "000021" + '.npy'))
# example_data = example_data.reshape(len(example_data), -1, 3)
# example_data = torch.from_numpy(example_data).float()
# target skeleton created with device to allow forward kinematics on GPU when possible
# tgt_skel = Skeleton(n_raw_offsets, kinematic_chain, device_str)
# tgt_offsets = tgt_skel.get_offsets_joints(example_data[0])

l_idx1, l_idx2 = 5, 8
fid_r, fid_l = [8, 11], [7, 10]
r_hip, l_hip = 2, 1
joints_num = 22


def process_file(positions, feet_thre, device, is_mesh=False):
    # positions expected as numpy array: (seq_len, joints_num, 3)

    # if not mesh, ensure positions is a torch tensor on CPU for numpy-based later functions
    if isinstance(positions, np.ndarray):
        positions = torch.from_numpy(positions).float().to(device)

    # New ground truth positions (keep a copy before local transformation)
    global_positions = positions.clone()

    """ Get Foot Contacts """

    def foot_detect(positions, thres):
        # positions: torch tensor (seq_len, joints, 3)
        velfactor = thres

        dl = positions[1:, fid_l, :] - positions[:-1, fid_l, :]
        feet_l = (dl.pow(2).sum(dim=-1) < velfactor).float()

        dr = positions[1:, fid_r, :] - positions[:-1, fid_r, :]
        feet_r = (dr.pow(2).sum(dim=-1) < velfactor).float()
        return feet_l, feet_r


    feet_l, feet_r = foot_detect(positions, feet_thre)

    '''Quaternion and Cartesian representation'''
    r_rot = None

    def get_rifke(positions):
        # Local pose
        positions[..., 0] = positions[..., 0] - positions[:, 0:1, 0]
        positions[..., 2] = positions[..., 2] - positions[:, 0:1, 2]
        # All pose face Z+
        q_expand = r_rot[:, None, :].repeat(1, positions.shape[1], 1)
        positions = qrot(q_expand, positions)
        return positions

    def get_cont6d_params(positions):
        # positions is a torch tensor on device; Skeleton provides numpy IK so call it on CPU
        skel = Skeleton(n_raw_offsets, kinematic_chain, 'cpu')
        quat_params_np = skel.inverse_kinematics_np(positions, face_joint_indx, smooth_forward=True)

        # convert quat params to torch on device
        quat_params = quat_params_np.float().to(device)

        # Quaternion to continuous 6D (torch)
        cont_6d_params = quaternion_to_cont6d(quat_params)

        # root rotation
        r_rot_local = quat_params[:, 0].clone()

        # Root linear velocity
        velocity = (positions[1:, 0] - positions[:-1, 0]).clone()
        velocity = qrot(r_rot_local[1:], velocity)

        # Root angular velocity
        r_velocity = qmul(r_rot_local[1:], qinv(r_rot_local[:-1]))

        return cont_6d_params, r_velocity, velocity, r_rot_local


    cont_6d_params, r_velocity, velocity, r_rot = get_cont6d_params(positions)
    positions = get_rifke(positions)

    '''Root height'''
    root_y = positions[:, 0, 1:2]

    '''Root rotation and linear velocity'''
    # (seq_len-1, 1) rotation velocity along y-axis
    # (seq_len-1, 2) linear velovity on xz plane
    r_velocity_scalar = torch.asin(r_velocity[:, 2:3])
    l_velocity = velocity[:, [0, 2]]
    root_data = torch.cat([r_velocity_scalar, l_velocity, root_y[:-1]], dim=-1)

    '''Get Joint Rotation Representation'''
    rot_data = cont_6d_params[:, 1:].reshape(len(cont_6d_params), -1)

    '''Get Joint Rotation Invariant Position Represention'''
    ric_data = positions[:, 1:].reshape(len(positions), -1)

    '''Get Joint Velocity Representation'''
    r_expand = r_rot[:-1].unsqueeze(1).repeat(1, global_positions.shape[1], 1)
    local_vel = qrot(r_expand, (global_positions[1:] - global_positions[:-1]))
    local_vel = local_vel.reshape(len(local_vel), -1)

    data = root_data
    data = torch.cat([data, ric_data[:-1]], dim=-1)
    data = torch.cat([data, rot_data[:-1]], dim=-1)
    data = torch.cat([data, local_vel], dim=-1)
    # feet_l and feet_r are (seq-1, n_feet) (e.g. 2), so concatenate directly
    data = torch.cat([data, feet_l, feet_r], dim=-1)

    return data, global_positions, positions, l_velocity


def back_process(data, device, is_mesh=False):
    data, ground_positions, positions, l_velocity = process_file(data, 0.002, device=device, is_mesh=is_mesh)
    # convert to numpy for backward compatibility with callers
    return data[:, :67].cpu().numpy()

"""Retain per-step controls and save the poses sampled by the 25 Hz renderer."""
from io import BytesIO
from pathlib import Path
import shutil
from zipfile import ZIP_DEFLATED, ZIP_LZMA, ZipFile, ZipInfo

import numpy as np



def encode_controls(ctrl):
    # Subtract uint64 bit patterns modulo 2**64. This preserves every
    # float64 control bit, including sign, and improves lossless packing.
    bits = np.ascontiguousarray(ctrl.T,dtype='<f8').view('<u8')
    first = bits.copy()
    first[:,1:] = bits[:,1:] - bits[:,:-1]
    second = first.copy()
    second[:,1:] = first[:,1:] - first[:,:-1]
    return second.view('u1').reshape(*second.shape,8).transpose(0,2,1).copy()


def read_controls(trace):
    if 'ctrl' in trace:
        return trace['ctrl']
    packed = trace['ctrl_delta2_bytes']
    words = np.ascontiguousarray(packed.transpose(0,2,1)).view('<u8')[:,:,0]
    first = np.cumsum(words,axis=1,dtype='<u8')
    bits = np.cumsum(first,axis=1,dtype='<u8')
    return bits.view('<f8').T


def encode_trace(qpos, qvel, ctrl, diagnostic, contact_diagnostic, include_controls=True, stride=40, checkpoint_step=None, boundary_steps=None):
    final_step = len(ctrl)
    if len(qpos) != final_step + 1 or len(qvel) != len(qpos):
        raise ValueError('expected one more state than applied controls')
    # Integration is at 1 kHz. Preserve exact sample indices and the final state.
    if not isinstance(stride, int) or stride <= 0:
        raise ValueError('invalid diagnostic sample stride')
    if include_controls and stride != 40:
        raise ValueError('full delivery uses 25 Hz poses')
    sample_steps = np.arange(0, final_step + 1, stride, dtype=np.int64)
    if sample_steps[-1] != final_step:
        sample_steps = np.append(sample_steps, final_step)
    archive = BytesIO()
    arrays = dict(
        qpos=qpos[sample_steps].astype(np.float32),
        qpos_step=sample_steps,
        diagnostic=np.asarray(diagnostic),
        contact_diagnostic=np.asarray(contact_diagnostic),
        initial_qpos64=qpos[0], initial_qvel64=qvel[0],
        final_qpos64=qpos[-1], final_qvel64=qvel[-1],
    )
    if checkpoint_step is not None:
        if not 0 < checkpoint_step <= final_step:
            raise ValueError('checkpoint must follow at least one executed step')
        arrays.update(milestone_step=np.array(checkpoint_step, dtype=np.int64),
                      milestone_qpos64=qpos[checkpoint_step], milestone_qvel64=qvel[checkpoint_step],
                      milestone_ctrl64=ctrl[checkpoint_step-1])
    if boundary_steps is not None:
        step = np.asarray(boundary_steps,dtype=np.int64)
        if step.ndim != 1 or np.any(step<1) or np.any(step>final_step) or np.any(np.diff(step)<=0):
            raise ValueError('invalid exact boundary indices')
        arrays.update(boundary_step=step,boundary_qpos64=qpos[step],boundary_qvel64=qvel[step],boundary_ctrl64=ctrl[step-1])
    if include_controls and boundary_steps is not None and final_step:
        arrays['ctrl_delta2_bytes'] = encode_controls(ctrl)
        arrays['last_ctrl64'] = ctrl[-1]
    elif include_controls:
        arrays['ctrl'] = ctrl
    elif final_step:
        arrays['last_ctrl64'] = ctrl[-1]
    if include_controls and boundary_steps is not None:
        with ZipFile(archive,'w') as zipped:
            for name, array in arrays.items():
                method = ZIP_LZMA if name in ('ctrl','ctrl_delta2_bytes') else ZIP_DEFLATED
                info = ZipInfo(f'{name}.npy')
                info.compress_type = method
                with zipped.open(info,'w',force_zip64=True) as member:
                    values = np.asfortranarray(array) if name == 'ctrl' else np.asarray(array)
                    np.lib.format.write_array(member,values,allow_pickle=False)
    else:
        np.savez_compressed(archive, **arrays)
    return archive.getbuffer(), sample_steps


def write_compact_trace(path, qpos, qvel, ctrl, diagnostic, contact_diagnostic,
                        max_output_bytes, free_floor_bytes, include_controls=True, stride=40, checkpoint_step=None, boundary_steps=None):
    payload, sample_steps = encode_trace(qpos,qvel,ctrl,diagnostic,contact_diagnostic,
                                         include_controls,stride,checkpoint_step,boundary_steps)
    directory = Path(path).parent
    existing = sum(p.stat().st_size for p in directory.rglob('*') if p.is_file())
    if (existing + len(payload) > max_output_bytes
            or shutil.disk_usage(directory).free - len(payload) < free_floor_bytes):
        raise RuntimeError('compact trace would exceed registered storage protection')
    part = path.with_suffix('.partial.npz')
    part.write_bytes(payload)
    part.replace(path)
    return {'qpos_samples': len(sample_steps), 'control_samples': len(ctrl) if include_controls else min(1, len(ctrl)),
            'qpos_sample_hz': 1000/stride, 'milestone_step': checkpoint_step, 'path_final_step': int(sample_steps[-1]),
            'compressed_bytes': len(payload)}

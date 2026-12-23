"""Reject incomplete supervision and source overlap between splits."""
import json
import numpy as np
import pytest
from microsegapt.data import load_input, prepare_bank

def specimen(path):
    np.savez(path, coords=np.zeros((8,3),np.float32), mc=np.ones(8,np.float32),
             element_ids=np.zeros(8,np.int16), element_names=np.array(['Ni']),
             phase=np.zeros(8,np.uint8), valid_phase=np.ones(8,np.uint8))

def test_input_needs_coordinates_and_mass_to_charge_only(tmp_path):
    np.savez(tmp_path/'raw.npz', coords=np.zeros((8,3)), mc=np.ones(8))
    assert 'names' not in load_input(tmp_path/'raw.npz')
    with pytest.raises(ValueError,match='Expected aligned arrays'):load_input(tmp_path/'raw.npz', identities=True)

def test_bank_preserves_split_and_masks_missing_heads(tmp_path):
    specimen(tmp_path/'source.npz')
    manifest=tmp_path/'sources.json'
    manifest.write_text(json.dumps({'records':[dict(path='source.npz',key='training',split='train',family='synthetic_control',native_domain='synthetic',annotation_provenance='simulator fixture')]}))
    prepare_bank(manifest,tmp_path/'bank')
    assert not np.load(tmp_path/'bank/training/valid_ordering.npy').any()

def test_bank_rejects_source_leakage(tmp_path):
    specimen(tmp_path/'source.npz')
    row=dict(path='source.npz',family='synthetic_control',native_domain='synthetic',annotation_provenance='simulator fixture')
    manifest=tmp_path/'sources.json'
    manifest.write_text(json.dumps({'records':[{**row,'key':'a','split':'train'},{**row,'key':'b','split':'test'}]}))
    with pytest.raises(ValueError,match='different splits'):prepare_bank(manifest,tmp_path/'bank')

@pytest.mark.parametrize('name', ['folder/field', 'folder\\field', 'drive:name'])
def test_array_names_are_not_paths(tmp_path, name):
    path = tmp_path / 'record.npz'
    np.savez(path, coords=np.zeros((8, 3)), mc=np.ones(8), **{name: np.ones(8)})
    with pytest.raises(ValueError, match='simple array names'):
        load_input(path)

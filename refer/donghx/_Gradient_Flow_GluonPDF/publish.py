"""Publish a completed archive into the requested precreated ensemble folders."""
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import json
import os
from pathlib import Path
import sys

from organize import ALIASES, DIRECTIONS, STAGE, digest, write_json

TARGET = Path('/public/group/lqcd/donghx/Ope_Gluon/Result_hyp_4D_10times/Gradient_flow')


def verify(root, receipt):
    path = root/'index.csv'
    assert digest(path)==receipt['index_sha256'] and digest(root/'flow_grid.csv')==receipt['flow_grid_sha256']
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows)==receipt['product_count']

    def check(row):
        directory = root/row['archive_path']
        assert directory.is_dir() and (directory/'metadata.json').is_file(), directory
        if row['layout']=='packed_v2':
            assert (directory/'ope.npy').is_file(), directory
            assert len([entry for entry in directory.iterdir()
                        if entry.name.startswith(('Unpol_','Helicity_'))])==9,directory
        else:
            assert all((directory/name).is_file() for name in ('TU.npy','SU.npy','TH.npy','SH.npy')),directory
    with ThreadPoolExecutor(12) as pool:
        for _ in pool.map(check,rows):
            pass


def publish(label):
    assert label in ALIASES
    source = STAGE/label
    destination = TARGET/label
    record = json.loads((source/'complete.json').read_bytes())
    assert record['ensemble']==label
    expected = {'C24P29': (34, 33184), 'E32P29': (38, 64600), 'F32P30': (74, 65638),
                'H48P32': (27, 36747)}
    assert (record['group_count'],record['product_count'])==expected[label],record
    if label=='H48P32':
        assert not destination.exists() and not destination.is_symlink(),destination
        verify(source,record)
        os.rename(source,destination)
        print(label,record['group_count'],record['product_count'],flush=True)
        return
    assert destination.is_dir() and not destination.is_symlink()
    with (destination/'.publish.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        # Both trees are on the same shared filesystem. Move each completed
        # directory without copying its component files.
        for name in (*DIRECTIONS,'index.csv','flow_grid.csv'):
            src, dst = source/name,destination/name
            if src.exists():
                assert not dst.exists() and not dst.is_symlink(),dst
                os.rename(src,dst)
            else:
                assert dst.exists(),dst
        verify(destination,record)
        write_json(destination/'complete.json',record)
    print(label,record['group_count'],record['product_count'],flush=True)


if __name__ == '__main__':
    for ensemble in sys.argv[1:]:
        publish(ensemble)

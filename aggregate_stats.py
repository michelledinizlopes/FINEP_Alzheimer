#!/usr/bin/env python3
"""
Agregador de estatísticas por (Subject, Session).
Procura recursivamente em um diretório:
  - <dir>/stats.tsv
  - <dir>/<qualquer subdir>/stats/aseg+DKT.stats
e gera um CSV único.

Uso:
    python3 aggregate_stats.py <input_dir> <output_csv> [progress_file] [sujeitos_csv]
"""

import csv
import json
import os
import re
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np

EXPECTED_COLUMNS = [
    'Subject', 'Session',
    'Left-Cerebral-White-Matter', 'Left-Lateral-Ventricle', 'Left-Inf-Lat-Vent',
    'Left-Cerebellum-White-Matter', 'Left-Cerebellum-Cortex', 'Left-Thalamus',
    'Left-Caudate', 'Left-Putamen', 'Left-Pallidum',
    '3rd-Ventricle', '4th-Ventricle', 'Brain-Stem',
    'Left-Hippocampus', 'Left-Amygdala', 'CSF',
    'Left-Accumbens-area', 'Left-VentralDC', 'Left-choroid-plexus',
    'Right-Lateral-Ventricle', 'Right-Inf-Lat-Vent', 'Right-Thalamus',
    'Right-Caudate', 'Right-Putamen', 'Right-Hippocampus',
    'Right-Accumbens-area', 'Right-VentralDC', 'Right-choroid-plexus',
    'WM-hypointensities',
    'ctx-lh-caudalanteriorcingulate', 'ctx-lh-caudalmiddlefrontal',
    'ctx-lh-cuneus', 'ctx-lh-entorhinal', 'ctx-lh-fusiform',
    'ctx-lh-inferiorparietal', 'ctx-lh-inferiortemporal',
    'ctx-lh-isthmuscingulate', 'ctx-lh-lateraloccipital',
    'ctx-lh-lateralorbitofrontal', 'ctx-lh-lingual',
    'ctx-lh-medialorbitofrontal', 'ctx-lh-middletemporal',
    'ctx-lh-parahippocampal', 'ctx-lh-paracentral',
    'ctx-lh-parsopercularis', 'ctx-lh-parsorbitalis',
    'ctx-lh-parstriangularis', 'ctx-lh-pericalcarine',
    'ctx-lh-postcentral', 'ctx-lh-posteriorcingulate',
    'ctx-lh-precentral', 'ctx-lh-precuneus',
    'ctx-lh-rostralanteriorcingulate', 'ctx-lh-rostralmiddlefrontal',
    'ctx-lh-superiorfrontal', 'ctx-lh-superiorparietal',
    'ctx-lh-superiortemporal', 'ctx-lh-supramarginal',
    'ctx-lh-transversetemporal', 'ctx-lh-insula',
    'ctx-rh-caudalanteriorcingulate', 'ctx-rh-caudalmiddlefrontal',
    'ctx-rh-cuneus', 'ctx-rh-entorhinal', 'ctx-rh-fusiform',
    'ctx-rh-inferiorparietal', 'ctx-rh-inferiortemporal',
    'ctx-rh-isthmuscingulate', 'ctx-rh-lateraloccipital',
    'ctx-rh-lingual', 'ctx-rh-medialorbitofrontal',
    'ctx-rh-middletemporal', 'ctx-rh-parahippocampal',
    'ctx-rh-paracentral', 'ctx-rh-parsopercularis',
    'ctx-rh-parsorbitalis', 'ctx-rh-parstriangularis',
    'ctx-rh-pericalcarine', 'ctx-rh-postcentral',
    'ctx-rh-posteriorcingulate', 'ctx-rh-precuneus',
    'ctx-rh-rostralanteriorcingulate', 'ctx-rh-rostralmiddlefrontal',
    'ctx-rh-superiorfrontal', 'ctx-rh-superiortemporal',
    'ctx-rh-supramarginal', 'ctx-rh-transversetemporal',
    'ctx-rh-insula',
    'hpcr_wm_left', 'hpcr_wm_right',
    'Right_choroid_volume', 'Left_choroid_volume',
    'AD',
    'Age', 'GENDER',
]

# dx1 values that map to AD=0 (cognitively normal / no dementia)
_AD_NORMAL = {
    'Cognitively normal',
    'No dementia',
}

# dx1 values that map to AD=None (ambiguous / non-AD dementia — kept as empty cell)
_AD_AMBIGUOUS = {
    '0.5 in memory only',
    'DAT',
    'DLBD- primary',
    'DLBD, primary',
    'Frontotemporal demt. prim',
    'Incipient demt PTP',
    'Non AD dem- Other primary',
    'Unc: impair reversible',
    'Unc: ques. Impairment',
    'uncertain dementia',
    'uncertain- possible NON AD dem',
    'Vascular Demt- primary',
}


def _dx1_to_ad(dx1_raw):
    """Map a raw dx1 string to 0, 1, or None (ambiguous/missing)."""
    val = (dx1_raw or '').strip()
    if not val or val in ('.', '(vazio)'):
        return None
    if val in _AD_NORMAL:
        return 0
    if val in _AD_AMBIGUOUS:
        return None
    # Everything else (all "AD dem ..." variants, "AD Dementia", etc.) → 1
    return 1


def load_ad_lookup(csv_path):
    """Return {mr_id: 0|1|None} from Sujeitos_Completo_Detalhe.csv.

    Key format: 'OAS30001_MR_d0129' (matches column 'MR ID').
    Value None means ambiguous dx1 — will be stored as empty string.
    """
    lookup = {}
    csv_path = Path(csv_path)
    if not csv_path.exists():
        print(f"  ! AVISO: sujeitos_csv não encontrado: {csv_path}", flush=True)
        return lookup
    with open(csv_path, 'r', encoding='utf-8', errors='replace') as f:
        reader = csv.DictReader(f)
        for row in reader:
            mr_id = row.get('MR ID', '').strip()
            if not mr_id:
                continue
            dx1 = row.get('dx1', '')
            lookup[mr_id] = _dx1_to_ad(dx1)
    print(f"  AD lookup: {len(lookup)} entradas carregadas de {csv_path.name}", flush=True)
    return lookup


def compute_voxel_count(nii_path):
    """Return raw voxel count (np.sum) of a binary NIfTI mask, or '' on failure."""
    nii_path = Path(nii_path)
    if not nii_path.exists():
        return ''
    try:
        img = nib.load(str(nii_path))
        data = img.get_fdata()
        return float(np.sum(data))
    except Exception as e:
        print(f"  ! erro ao ler {nii_path}: {e}", flush=True)
        return ''


def parse_aseg_stats(path):
    """Lê aseg+DKT.stats e devolve {StructName: Volume_mm3}."""
    data = {}
    try:
        with open(path, 'r', encoding='utf-8', errors='replace') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                parts = line.split()
                if len(parts) < 5:
                    continue
                try:
                    volume = float(parts[3])
                    struct_name = parts[4]
                    data[struct_name] = volume
                except (ValueError, IndexError):
                    continue
    except OSError as e:
        print(f"  ! erro ao ler {path}: {e}", flush=True)
    return data


def parse_stats_tsv(path):
    """Lê stats.tsv. Devolve (metadata, {(StructName, hemi): {NVoxels, SurfaceArea}})."""
    metadata = {}
    structures = {}
    try:
        with open(path, 'r', encoding='utf-8', errors='replace') as f:
            lines = f.readlines()
    except OSError as e:
        print(f"  ! erro ao ler {path}: {e}", flush=True)
        return metadata, structures

    data_lines = []
    for line in lines:
        s = line.strip()
        if not s:
            continue
        if s.startswith('#'):
            m = re.match(r'#\s*([A-Za-z_][\w]*)\s*=\s*(.+)', s)
            if m:
                metadata[m.group(1)] = m.group(2).strip()
        else:
            data_lines.append(line.rstrip('\n'))

    if not data_lines:
        return metadata, structures

    def split_row(s):
        if '\t' in s:
            return s.split('\t')
        return s.split()

    header = split_row(data_lines[0])
    try:
        idx_nv = header.index('NVoxels')
        idx_hemi = header.index('Hemisphere')
        idx_sa = header.index('SurfaceArea')
        idx_sn = header.index('StructName')
    except ValueError:
        return metadata, structures

    for line in data_lines[1:]:
        parts = split_row(line)
        if len(parts) <= max(idx_nv, idx_hemi, idx_sa, idx_sn):
            continue
        try:
            nv = float(parts[idx_nv])
            hemi = parts[idx_hemi].strip().lower()
            sa = float(parts[idx_sa])
            sn = parts[idx_sn].strip()
            structures[(sn, hemi)] = {'NVoxels': nv, 'SurfaceArea': sa}
        except (ValueError, IndexError):
            continue

    return metadata, structures


def build_row(stats_tsv_path, aseg_path, ad_lookup):
    metadata, stats_structs = parse_stats_tsv(stats_tsv_path)
    aseg_data = parse_aseg_stats(aseg_path) if aseg_path else {}

    row = {col: '' for col in EXPECTED_COLUMNS}
    row['Subject'] = metadata.get('Subject', '')
    row['Session'] = metadata.get('Session', '')
    row['Age'] = metadata.get('Age', '')
    row['GENDER'] = metadata.get('Biological_Sex', '')

    # Volumes do aseg para cada nome de estrutura existente nas colunas esperadas.
    for col in EXPECTED_COLUMNS:
        if col in aseg_data:
            row[col] = aseg_data[col]

    # hpcr_wm vem apenas do stats.tsv. Usamos SurfaceArea como valor.
    if ('hpcr_wm', 'left') in stats_structs:
        row['hpcr_wm_left'] = stats_structs[('hpcr_wm', 'left')]['SurfaceArea']
    if ('hpcr_wm', 'right') in stats_structs:
        row['hpcr_wm_right'] = stats_structs[('hpcr_wm', 'right')]['SurfaceArea']

    # Choroid volumes — raw voxel count das máscaras NIfTI no subdir mri/
    mri_dir = stats_tsv_path.parent / 'mri'
    row['Left_choroid_volume'] = compute_voxel_count(mri_dir / 'left_choroid.nii.gz')
    row['Right_choroid_volume'] = compute_voxel_count(mri_dir / 'right_choroid.nii.gz')

    # AD label via join exato: MR ID = OAS<subj>_MR_d<session_zeropad4>
    subj = (row['Subject'] or '').strip()
    session = (row['Session'] or '').strip()
    if subj and session:
        try:
            mr_id = f"{subj}_MR_d{int(session):04d}"
            ad = ad_lookup.get(mr_id)
            row['AD'] = '' if ad is None else ad
        except (ValueError, TypeError):
            row['AD'] = ''

    return row


def find_pairs(root):
    """Devolve [(stats_tsv_path, aseg_stats_path|None), ...]."""
    pairs = []
    root = Path(root)
    for stats_tsv in root.rglob('stats.tsv'):
        parent = stats_tsv.parent
        aseg_path = None
        # procura em subdiretórios primeiro
        for cand in parent.rglob('stats/aseg+DKT.stats'):
            if cand != stats_tsv:
                aseg_path = cand
                break
        pairs.append((stats_tsv, aseg_path))
    return pairs


def write_progress(progress_file, current, total, message=''):
    if not progress_file:
        return
    pct = (current / total * 100.0) if total > 0 else 0.0
    payload = {
        'current': current,
        'total': total,
        'pct': pct,
        'msg': message,
        'ts': time.time(),
    }
    try:
        tmp = f"{progress_file}.tmp"
        with open(tmp, 'w') as f:
            json.dump(payload, f)
        os.replace(tmp, progress_file)
    except OSError:
        pass


def main():
    if len(sys.argv) < 3:
        print("Uso: aggregate_stats.py <input_dir> <output_csv> [progress_file] [sujeitos_csv]")
        sys.exit(1)

    input_dir = sys.argv[1]
    output_csv = sys.argv[2]
    progress_file = sys.argv[3] if len(sys.argv) > 3 else None
    sujeitos_csv = sys.argv[4] if len(sys.argv) > 4 else 'Sujeitos_Completo_Detalhe.csv'

    if not os.path.isdir(input_dir):
        print(f"ERRO: diretório inválido: {input_dir}")
        sys.exit(2)

    print(f"[{time.strftime('%H:%M:%S')}] Carregando lookup AD de {sujeitos_csv} ...", flush=True)
    ad_lookup = load_ad_lookup(sujeitos_csv)

    print(f"[{time.strftime('%H:%M:%S')}] Pesquisando arquivos em {input_dir} ...", flush=True)
    pairs = find_pairs(input_dir)
    total = len(pairs)
    print(f"[{time.strftime('%H:%M:%S')}] Encontradas {total} ocorrências de stats.tsv", flush=True)

    write_progress(progress_file, 0, total, 'iniciando')

    rows = []
    for i, (stats_tsv, aseg) in enumerate(pairs, start=1):
        try:
            row = build_row(stats_tsv, aseg, ad_lookup)
            rows.append(row)
            tag = f"{row.get('Subject', '?')}/{row.get('Session', '?')}"
        except Exception as e:
            tag = f"ERRO {e}"
            print(f"  ! falha em {stats_tsv}: {e}", flush=True)

        print(f"[{i}/{total}] {tag}  ({stats_tsv})", flush=True)
        write_progress(progress_file, i, total, f"{tag}")

    out_dir = os.path.dirname(os.path.abspath(output_csv))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with open(output_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=EXPECTED_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    write_progress(progress_file, total, total, 'concluído')
    print(f"[{time.strftime('%H:%M:%S')}] CSV gerado: {output_csv} ({len(rows)} linhas)", flush=True)


if __name__ == '__main__':
    main()

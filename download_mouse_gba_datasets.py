"""
download_mouse_gba_datasets.py
==============================
Downloads real, public Mouse Gut-Brain Axis (GBA) multi-omics datasets from
NCBI GEO and EMBL-EBI MGnify (+ ENA sample metadata) for training and validating
the CognoBiome Digital Twin framework.

Output directory: ./dataset/mouse_gba_downloaded/
"""
import os
import json
import gzip
import urllib.parse
import requests

OUT_BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset", "mouse_gba_downloaded")
os.makedirs(OUT_BASE, exist_ok=True)
HEADERS = {"User-Agent": "CognoBiome-MouseGBA-Pipeline/1.0"}


def download_file(url: str, dest: str) -> int:
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return os.path.getsize(dest)
    r = requests.get(url, headers=HEADERS, timeout=(10, 30), stream=True)
    r.raise_for_status()
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    with open(tmp, "wb") as f:
        for chunk in r.iter_content(chunk_size=65536):
            if chunk:
                f.write(chunk)
    os.replace(tmp, dest)
    return os.path.getsize(dest)


def fetch_geo_datasets():
    geo_specs = [
        ("GSE125441", [
            "GSE125441_BLO_NormReadCounts.csv.gz",
            "GSE125441_HIP_NormReadCounts.csv.gz",
            "GSE125441_HYP_NormReadCounts.csv.gz",
            "GSE125441_PFC_NormReadCounts.csv.gz",
        ]),
        ("GSE351532", [
            "GSE351532_IMB064_brain_TPM.tsv.gz",
            "GSE351532_IMB064_brain_expected_count.tsv.gz",
        ]),
        ("GSE338627", ["GSE338627_counts.csv.gz"]),
        ("GSE327915", ["GSE327915_count_fpkm_matrix.tsv.gz"]),
    ]

    log = []
    for acc, suppl_files in geo_specs:
        gdir = os.path.join(OUT_BASE, "geo", acc)
        os.makedirs(gdir, exist_ok=True)
        prefix = acc[:-3] + "nnn"
        # Matrix file
        mat_url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{prefix}/{acc}/matrix/{acc}_series_matrix.txt.gz"
        try:
            sz = download_file(mat_url, os.path.join(gdir, f"{acc}_series_matrix.txt.gz"))
            print(f"  [GEO] {acc} series_matrix: {sz:,} bytes")
            log.append({"source": "GEO", "accession": acc, "file": "series_matrix", "bytes": sz})
        except Exception as e:
            print(f"  [GEO] {acc} series_matrix FAILED: {e}")

        for fn in suppl_files:
            url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{prefix}/{acc}/suppl/{fn}"
            try:
                sz = download_file(url, os.path.join(gdir, fn))
                print(f"  [GEO] {acc} {fn}: {sz:,} bytes")
                log.append({"source": "GEO", "accession": acc, "file": fn, "bytes": sz})
            except Exception as e:
                print(f"  [GEO] {acc} {fn} FAILED: {e}")
    return log


def fetch_mgnify_datasets():
    studies = [
        ("MGYS00002182", "PRJEB24854", "Mouse FMT amyloidosis tauopathy gliosis (WT vs ADLP)"),
        ("MGYS00002347", "PRJEB25824", "Effect of OEA on gut microbiota in mice"),
        ("MGYS00006102", "PRJEB44042", "Kefir ameliorates microbiota-gut-brain axis in mice"),
        ("MGYS00001750", "PRJEB8493",  "Antibiotic-treated mice gut microbiome"),
        ("MGYS00006053", "PRJEB19198", "Dysbiotic gut microbiota transfer in mice"),
    ]
    log = []
    for sid, ena_hint, desc in studies:
        mdir = os.path.join(OUT_BASE, "mgnify", sid)
        os.makedirs(mdir, exist_ok=True)

        # 1. Study metadata
        r_study = requests.get(f"https://www.ebi.ac.uk/metagenomics/api/v1/studies/{sid}",
                               headers=HEADERS, timeout=30)
        study_json = r_study.json()
        with open(os.path.join(mdir, "study_info.json"), "w", encoding="utf-8") as f:
            json.dump(study_json, f, indent=2)
        bioproject = study_json.get("data", {}).get("attributes", {}).get("bioproject") or ena_hint

        # 2. Downloads list (taxonomic abundance TSVs, diversity, GO)
        r_dl = requests.get(f"https://www.ebi.ac.uk/metagenomics/api/v1/studies/{sid}/downloads",
                            headers=HEADERS, timeout=30)
        for item in r_dl.json().get("data", []):
            dl_url = item["links"]["self"]
            fname = dl_url.split("/")[-1]
            # Download taxonomy and diversity files (SSU preferred)
            if any(k in fname.lower() for k in ["taxonomy", "diversity"]):
                try:
                    sz = download_file(dl_url, os.path.join(mdir, fname))
                    print(f"  [MGnify] {sid} {fname}: {sz:,} bytes")
                    log.append({"source": "MGnify", "study": sid, "file": fname, "bytes": sz})
                except Exception as e:
                    print(f"  [MGnify] {sid} {fname} FAILED: {e}")

        # 3. Paginated sample metadata from MGnify
        all_samples = []
        next_url = f"https://www.ebi.ac.uk/metagenomics/api/v1/studies/{sid}/samples?page_size=100"
        while next_url:
            rs = requests.get(next_url, headers=HEADERS, timeout=30).json()
            all_samples.extend(rs.get("data", []))
            next_url = rs.get("links", {}).get("next")
        with open(os.path.join(mdir, "mgnify_samples.json"), "w", encoding="utf-8") as f:
            json.dump(all_samples, f, indent=2)

        # 4. ENA Portal API run/sample metadata (maps run_accession <-> sample_alias <-> sample_title)
        try:
            ena_url = (
                "https://www.ebi.ac.uk/ena/portal/api/filereport"
                f"?accession={urllib.parse.quote(bioproject)}"
                "&result=read_run"
                "&fields=run_accession,sample_accession,secondary_sample_accession,sample_alias,sample_title,scientific_name,experiment_title"
                "&format=tsv"
            )
            sz_ena = download_file(ena_url, os.path.join(mdir, "ena_run_metadata.tsv"))
            print(f"  [ENA] {sid} ({bioproject}) metadata: {sz_ena:,} bytes | {len(all_samples)} MGnify samples")
        except Exception as e:
            print(f"  [ENA] {sid} ({bioproject}) metadata FAILED: {e}")
    return log


if __name__ == "__main__":
    print("=== Downloading Real Mouse Gut-Brain Datasets ===")
    glog = fetch_geo_datasets()
    mlog = fetch_mgnify_datasets()
    manifest = {"geo": glog, "mgnify": mlog}
    with open(os.path.join(OUT_BASE, "download_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nDone! Downloaded {len(glog)} GEO files and {len(mlog)} MGnify abundance tables.")

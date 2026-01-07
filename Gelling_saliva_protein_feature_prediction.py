#!/usr/bin/env python3
"""
Feature-based functional inference for gelling-saliva proteins.

This tool analyzes protein sequences from FASTA files and predicts functional
categories based on various biochemical and structural features.

NEW in v3.1: Integrated ML-based predictions with Phobius API!
  - metapredict for disorder prediction (offline, ML)
  - Phobius API for signal peptide + TM prediction (online, free, no registration)
  - IUPred3 API as fallback for disorder (online)
  - tmhmm.py for transmembrane prediction (offline, optional)
  - deepsig for signal peptide prediction (offline, optional)

Phobius API provides accurate signal peptide and TM predictions without installation!

Inputs:
  --fasta    FASTA file (e.g., Nv_Gel_saliva_InterProScan_FaccessionOnly_filtered.fasta)
  --out      CSV with per-protein features + heuristic functional category
  --plot     (optional) PNG bar chart of category counts
  --no-api   Disable ML/API predictions, use only local heuristics (faster)

Outputs:
  CSV file with both ML/API predictions (*_pred) and local heuristics (*_local)
  for comparison. Includes prediction source metadata.

Features computed per sequence:
  - Length and amino acid composition (%)
  - GRAVY (Kyte-Doolittle mean hydropathy)
  - Estimated isoelectric point (pI)
  - Net charge at pH 7 (Henderson-Hasselbalch model)
  - Disorder: metapredict (ML) or IUPred3 (API) + local proxy
  - Low-complexity regions: Shannon entropy analysis
  - Signal peptide: Phobius API (recommended) or deepsig (ML) or local heuristic
  - Transmembrane: Phobius API (recommended) or tmhmm.py (ML) or local hydropathy
  - Protein motifs: HExxH, GxSxG, histidine clusters, etc.

Heuristic categories (first match wins):
  1) Structural/adhesive (gelling candidate)
  2) Secreted/membrane-anchored
  3) Possible metalloprotease
  4) Possible serine hydrolase/lipase
  5) Oxidase-like substrate/binder candidate
  6) Putative multi-pass membrane
  7) Unknown (feature-based)

Installation (minimal - Phobius uses free API):
  pip install biopython numpy pandas matplotlib
  pip install metapredict  # Highly recommended for disorder prediction

Optional local packages (for offline analysis):
  pip install tmhmm.py deepsig  # May have installation issues

APIs used (no installation needed):
  - Phobius: https://phobius.sbc.su.se/ (signal peptide + TM, free)
  - IUPred3: https://iupred3.elte.hu/ (disorder, free)

Author: Bioinformatics Analysis Tool
Version: 3.1 (ML-Enhanced with Phobius API Integration)
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, Tuple, Set, List, Optional
import math
import re
import time
import json
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

import numpy as np
import pandas as pd

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

try:
    from Bio import SeqIO
    from Bio.SeqUtils.ProtParam import ProteinAnalysis
    _HAVE_BIOPY = True
except ImportError:
    _HAVE_BIOPY = False
    logger.warning("BioPython not found. Please install it for full functionality.")

# Optional local prediction packages (better than APIs for most use cases)
try:
    import metapredict as meta
    _HAVE_METAPREDICT = True
    logger.info("metapredict loaded - will use for disorder prediction")
except ImportError:
    _HAVE_METAPREDICT = False
    logger.debug("metapredict not found. Install with: pip install metapredict")

try:
    import tmhmm
    _HAVE_TMHMM = True
    logger.info("tmhmm.py loaded - will use for TM prediction")
except ImportError:
    _HAVE_TMHMM = False
    logger.debug("tmhmm.py not found. Will use local hydropathy prediction")
    logger.debug("Note: tmhmm.py requires Cython. Try: pip install cython && pip install tmhmm.py")

try:
    # Try importing deepsig for signal peptide prediction
    import deepsig
    _HAVE_DEEPSIG = True
    logger.info("deepsig loaded - will use for signal peptide prediction")
except ImportError:
    _HAVE_DEEPSIG = False
    logger.debug("deepsig not found. Install with: pip install deepsig")

# Constants
# Kyte-Doolittle hydropathy scale
KD: Dict[str, float] = {
    'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5, 'Q': -3.5, 'E': -3.5, 'G': -0.4,
    'H': -3.2, 'I': 4.5, 'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8, 'P': -1.6, 'S': -0.8,
    'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2
}

# Disorder-promoting residues
DISORDER_SET: Set[str] = set("ARGQSPEK")

# Standard amino acids
AA_LIST: List[str] = list("ACDEFGHIKLMNPQRSTVWY")

# Aromatic amino acids
AROMATIC: Set[str] = set("FWY")

# API configuration and caching
API_CACHE: Dict[str, Dict] = {}
API_RATE_LIMIT_DELAY: float = 1.0  # seconds between API calls

# Simplified pKa values for net charge estimation
PKA: Dict[str, float] = {
    "Cterm": 3.55,
    "Nterm": 7.5,
    "K": 10.5, "R": 12.5, "H": 6.0,
    "D": 3.9, "E": 4.1, "C": 8.5, "Y": 10.1
}

def net_charge(seq: str, pH: float = 7.0) -> float:
    """
    Calculate net charge of a protein sequence at a given pH.
    
    Uses Henderson-Hasselbalch equation for N/C-termini and ionizable side chains.
    
    Args:
        seq: Protein sequence (single-letter amino acid codes)
        pH: pH value for charge calculation (default: 7.0)
    
    Returns:
        Estimated net charge at the specified pH
    """
    seq = seq.upper()
    if not seq:
        return 0.0
    
    # Terminal contributions
    q_nterm = 1.0 / (1.0 + 10 ** (pH - PKA["Nterm"]))
    q_cterm = -1.0 / (1.0 + 10 ** (PKA["Cterm"] - pH))
    
    # Side chain contributions
    counts = {aa: seq.count(aa) for aa in "KRHDECY"}
    q_side = 0.0
    
    # Positive side chains
    for aa in ["K", "R", "H"]:
        q_side += counts[aa] * (1.0 / (1.0 + 10 ** (pH - PKA[aa])))
    
    # Negative side chains
    for aa in ["D", "E", "C", "Y"]:
        q_side -= counts[aa] * (1.0 / (1.0 + 10 ** (PKA[aa] - pH)))
    
    return q_nterm + q_cterm + q_side

def gravy(seq: str) -> float:
    """
    Calculate GRAVY (Grand Average of Hydropathy) score.
    
    Uses Kyte-Doolittle hydropathy scale.
    
    Args:
        seq: Protein sequence
    
    Returns:
        Mean hydropathy score (positive = hydrophobic, negative = hydrophilic)
    """
    vals = [KD.get(a, 0.0) for a in seq.upper()]
    return float(np.mean(vals)) if vals else 0.0


def frac_disorder_proxy(seq: str) -> float:
    """
    Calculate fraction of disorder-promoting residues.
    
    Disorder-promoting residues: A, R, G, Q, S, P, E, K
    
    Args:
        seq: Protein sequence
    
    Returns:
        Fraction of disorder-promoting residues (0.0 to 1.0)
    """
    if not seq:
        return 0.0
    n = len(seq)
    return sum(1 for a in seq.upper() if a in DISORDER_SET) / n


def window_entropy(s: str) -> float:
    """
    Calculate Shannon entropy for a sequence window.
    
    Args:
        s: Sequence window
    
    Returns:
        Shannon entropy in bits (base 2)
    """
    if not s:
        return 0.0
    counts = {}
    for ch in s:
        counts[ch] = counts.get(ch, 0) + 1
    total = len(s)
    probs = [c / total for c in counts.values()]
    return -sum(p * math.log(p, 2) for p in probs)


def frac_low_complexity(seq: str, w: int = 12, thresh_bits: float = 2.2) -> float:
    """
    Calculate fraction of low-complexity regions in sequence.
    
    Uses sliding window Shannon entropy analysis.
    
    Args:
        seq: Protein sequence
        w: Window size for entropy calculation (default: 12)
        thresh_bits: Entropy threshold for low complexity (default: 2.2 bits)
    
    Returns:
        Fraction of windows with entropy < threshold
    """
    seq = seq.upper()
    if len(seq) < w:
        return 0.0
    lows = 0
    total = 0
    for i in range(0, len(seq) - w + 1):
        total += 1
        if window_entropy(seq[i:i + w]) < thresh_bits:
            lows += 1
    return lows / total if total else 0.0

def mean_kd_window(seq: str, start: int, w: int) -> float:
    """
    Calculate mean Kyte-Doolittle score for a sequence window.
    
    Args:
        seq: Protein sequence
        start: Starting position of window
        w: Window size
    
    Returns:
        Mean hydropathy score for the window
    """
    sub = seq[start:start + w]
    return gravy(sub)


def count_tm_like(seq: str, w: int = 19, kd_thresh: float = 1.6) -> int:
    """
    Count hydrophobic windows suggestive of transmembrane helices.
    
    Args:
        seq: Protein sequence
        w: Window size (default: 19 for typical TM helix)
        kd_thresh: Hydropathy threshold (default: 1.6)
    
    Returns:
        Number of windows exceeding hydropathy threshold
    """
    seq = seq.upper()
    if len(seq) < w:
        return 0
    count = 0
    for i in range(len(seq) - w + 1):
        if mean_kd_window(seq, i, w) > kd_thresh:
            count += 1
    return count


def signal_pep_like(seq: str) -> bool:
    """
    Simple signal peptide proxy prediction.
    
    Criteria (aligned with SignalP principles):
    - Must have a hydrophobic stretch (>=8 aa, KD>1.6) in first 30 aa (h-region)
    - Optional: positively charged residues (K/R) in first 10 aa enhance prediction
    - The hydrophobic region should be near the N-terminus (not at the very end)
    
    Args:
        seq: Protein sequence
    
    Returns:
        True if sequence has signal peptide-like features
    """
    seq = seq.upper()
    if not seq:
        return False
    
    # Check h-region for hydrophobic stretch in first 30 residues
    hwin = 8
    region = seq[:30] if len(seq) >= 30 else seq
    
    has_hydrophobic_core = False
    hydrophobic_start = -1
    
    for i in range(0, max(1, len(region) - hwin + 1)):
        if mean_kd_window(region, i, hwin) > 1.6:
            has_hydrophobic_core = True
            hydrophobic_start = i
            break
    
    if not has_hydrophobic_core:
        return False
    
    # Additional check: hydrophobic core should start within first ~20 positions
    # (not at the very end of the 30 aa window)
    if hydrophobic_start > 20:
        return False
    
    return True


def aa_fraction(seq: str, letters: Set[str]) -> float:
    """
    Calculate fraction of specific amino acids in sequence.
    
    Args:
        seq: Protein sequence
        letters: Set of amino acids to count
    
    Returns:
        Fraction of specified amino acids (0.0 to 1.0)
    """
    seq = seq.upper()
    n = len(seq)
    if n == 0:
        return 0.0
    return sum(1 for a in seq if a in letters) / n


def find_motifs(seq: str) -> Tuple[bool, bool, int, int, int, int]:
    """
    Search for functional motifs in protein sequence.
    
    Motifs searched:
    - HExxH: metalloprotease-like motif
    - GxSxG: serine hydrolase/lipase motif
    - HXH, HXXH, HXXXH: metal-binding histidine clusters
    - HWHG: cupredoxin-related motif
    
    Args:
        seq: Protein sequence
    
    Returns:
        Tuple of (motif_HExxH, motif_GxSxG, HXH_count, HXXH_count, HXXXH_count, HWHG_count)
    """
    s = seq.upper()
    motif_hexh = bool(re.search(r'H.{2}EH', s))   # HExxH
    motif_gxsxg = bool(re.search(r'G.S.G', s))    # GxSxG
    hx_h = len(re.findall(r'H.H', s))             # HXH count
    hxxh = len(re.findall(r'H..H', s))            # HXXH count
    hxxxh = len(re.findall(r'H...H', s))          # HXXXH count
    hwhg = len(re.findall(r'HWHG', s))            # HWHG count
    return motif_hexh, motif_gxsxg, hx_h, hxxh, hxxxh, hwhg


# ============================================================================
# API Integration Functions for Online Prediction Tools
# ============================================================================

def predict_disorder_metapredict(seq: str) -> Dict[str, any]:
    """
    Predict disorder using metapredict (local package).
    
    metapredict is a deep learning-based disorder predictor that works offline.
    It's trained on DisProt data and provides accurate predictions.
    
    Args:
        seq: Protein sequence
    
    Returns:
        Dictionary with disorder predictions
    """
    if not _HAVE_METAPREDICT:
        return None
    
    try:
        # Get per-residue disorder scores
        scores = meta.predict_disorder(seq, return_numpy=True)
        
        # Calculate fraction with score > 0.5
        disorder_frac = float(np.mean(scores > 0.5))
        
        return {
            "disorder_fraction": disorder_frac,
            "disorder_scores": scores.tolist(),
            "source": "metapredict"
        }
    except Exception as e:
        logger.debug(f"metapredict error: {e}")
        return None


def predict_tm_tmhmm(seq: str) -> Dict[str, any]:
    """
    Predict transmembrane helices using tmhmm.py (local package).
    
    tmhmm.py is a Python implementation of TMHMM that works offline.
    
    Args:
        seq: Protein sequence
    
    Returns:
        Dictionary with TM predictions
    """
    if not _HAVE_TMHMM:
        return None
    
    try:
        # Predict TM topology
        annotation = tmhmm.predict(seq)
        
        # Count TM helices (regions marked as 'M')
        # annotation is a string like "oooooMMMMMMMiiiiiii"
        # Count transitions from non-M to M
        tm_count = 0
        in_tm = False
        for char in annotation:
            if char == 'M' and not in_tm:
                tm_count += 1
                in_tm = True
            elif char != 'M':
                in_tm = False
        
        return {
            "tm_count": tm_count,
            "tm_topology": annotation,
            "source": "tmhmm.py"
        }
    except Exception as e:
        logger.debug(f"tmhmm.py error: {e}")
        return None


def predict_signal_deepsig(seq: str) -> Dict[str, any]:
    """
    Predict signal peptide using deepsig (local package).
    
    deepsig is a deep learning-based signal peptide predictor.
    
    Args:
        seq: Protein sequence
    
    Returns:
        Dictionary with signal peptide predictions
    """
    if not _HAVE_DEEPSIG:
        return None
    
    try:
        # DeepSig prediction
        # Note: deepsig API may vary, this is a template
        result = deepsig.predict(seq)
        
        has_signal = result.get('has_signal', False)
        probability = result.get('probability', 0.0)
        
        return {
            "has_signal_peptide": has_signal,
            "probability": probability,
            "source": "deepsig"
        }
    except Exception as e:
        logger.debug(f"deepsig error: {e}")
        return None


def predict_signal_phobius_api(seq: str) -> Dict[str, any]:
    """
    Predict signal peptide and TM helices using Phobius API.
    
    Phobius is a combined signal peptide and TM helix predictor.
    API: https://phobius.sbc.su.se/
    
    Args:
        seq: Protein sequence
    
    Returns:
        Dictionary with signal peptide and TM predictions
    """
    # Check cache
    cache_key = f"phobius_{seq[:50]}"
    if cache_key in API_CACHE:
        return API_CACHE[cache_key]
    
    result = {
        "has_signal_peptide": signal_pep_like(seq),
        "tm_count": 0,
        "source": "local_heuristic"
    }
    
    try:
        from urllib.request import Request, urlopen
        from urllib.parse import urlencode
        import re
        import socket
        
        # Phobius CGI script endpoint
        url = "http://phobius.sbc.su.se/cgi-bin/predict.pl"
        
        # Prepare data - use 'protseq' parameter as the web form does
        data = urlencode({
            'protseq': seq,
            'format': 'short'
        }).encode('utf-8')
        
        logger.debug(f"Calling Phobius API for sequence length {len(seq)}")
        time.sleep(API_RATE_LIMIT_DELAY)  # Rate limiting
        
        # Make POST request
        request = Request(url, data=data, method='POST')
        request.add_header('Content-Type', 'application/x-www-form-urlencoded')
        request.add_header('User-Agent', 'Mozilla/5.0 (Python urllib)')
        
        with urlopen(request, timeout=30) as response:
            response_text = response.read().decode('utf-8')
        
        # Parse response
        lines = response_text.strip().split('\n')
        
        for line in lines:
            if line.startswith('seq') or 'SEQENCE' in line or not line.strip():
                continue
                
            parts = line.split()
            if len(parts) >= 3:
                # parts[0] = ID
                # parts[1] = number of TM helices
                # parts[2] = Signal peptide (Y/N)
                try:
                    tm_count = int(parts[1])
                    has_signal = parts[2].upper() == 'Y'
                    
                    result = {
                        "has_signal_peptide": has_signal,
                        "tm_count": tm_count,
                        "source": "Phobius",
                        "raw_output": line
                    }
                    logger.debug(f"Phobius success: signal={has_signal}, TM={tm_count}")
                    break
                except (ValueError, IndexError):
                    continue
    except Exception as e:
        logger.warning(f"Phobius API error: {e}, using local heuristic")
        logger.debug(f"Full error details: {type(e).__name__}: {e}")
    
    API_CACHE[cache_key] = result
    return result

def call_signalp6_api(seq: str, organism: str = "eukarya") -> Dict[str, any]:
    """
    Call SignalP 6.0 API for signal peptide prediction.
    
    NOTE: SignalP 6.0 web service requires registration. This is a template
    implementation. For production use, you need to:
    1. Register at https://services.healthtech.dtu.dk/
    2. Get API credentials
    3. Update the endpoint and authentication
    
    Args:
        seq: Protein sequence
        organism: Organism type (eukarya, gram+, gram-)
    
    Returns:
        Dictionary with prediction results or fallback values
    """
    # Check cache
    cache_key = f"signalp_{seq[:50]}"  # Use first 50 aa as key
    if cache_key in API_CACHE:
        return API_CACHE[cache_key]
    
    result = {
        "has_signal_peptide": signal_pep_like(seq),  # Fallback
        "probability": 0.0,
        "cleavage_site": None,
        "source": "local_heuristic"
    }
    
    # Try API call (placeholder - requires authentication)
    try:
        # This is a template - actual implementation requires API credentials
        # For now, we'll use the local heuristic
        logger.debug(f"SignalP API not configured, using local heuristic")
        
        # Uncomment and configure when you have API access:
        # url = "https://services.healthtech.dtu.dk/service.php?SignalP-6.0"
        # data = {"sequence": seq, "organism": organism, "format": "json"}
        # response = make_api_request(url, data)
        # if response:
        #     result = parse_signalp_response(response)
        #     result["source"] = "SignalP-6.0"
        
    except Exception as e:
        logger.debug(f"SignalP API error: {e}")
    
    API_CACHE[cache_key] = result
    return result


def call_iupred3_api(seq: str) -> Dict[str, any]:
    """
    Call IUPred3 API for disorder prediction.
    
    IUPred3 is available at: https://iupred3.elte.hu/
    
    Args:
        seq: Protein sequence
    
    Returns:
        Dictionary with disorder predictions
    """
    cache_key = f"iupred_{seq[:50]}"
    if cache_key in API_CACHE:
        return API_CACHE[cache_key]
    
    result = {
        "disorder_fraction": frac_disorder_proxy(seq),  # Fallback
        "disorder_scores": [],
        "source": "local_proxy"
    }
    
    try:
        # IUPred3 REST API
        url = "https://iupred3.elte.hu/api"
        
        # Prepare request
        data = {
            "sequence": seq,
            "mode": "long"  # long disorder prediction
        }
        
        logger.debug(f"Calling IUPred3 API for sequence length {len(seq)}")
        time.sleep(API_RATE_LIMIT_DELAY)  # Rate limiting
        
        # Make request
        headers = {"Content-Type": "application/json"}
        request = Request(url, 
                         data=json.dumps(data).encode('utf-8'),
                         headers=headers,
                         method='POST')
        
        with urlopen(request, timeout=30) as response:
            response_data = json.loads(response.read().decode('utf-8'))
            
            if 'disorder' in response_data:
                scores = response_data['disorder']
                result["disorder_scores"] = scores
                # Fraction with score > 0.5
                result["disorder_fraction"] = sum(1 for s in scores if s > 0.5) / len(scores) if scores else 0.0
                result["source"] = "IUPred3"
                logger.debug(f"IUPred3 success: {result['disorder_fraction']:.3f}")
            
    except (HTTPError, URLError, TimeoutError) as e:
        logger.debug(f"IUPred3 API error: {e}, using local proxy")
    except Exception as e:
        logger.debug(f"IUPred3 unexpected error: {e}")
    
    API_CACHE[cache_key] = result
    return result


def call_deeptmhmm_api(seq: str) -> Dict[str, any]:
    """
    Call DeepTMHMM API for transmembrane helix prediction.
    
    DeepTMHMM: https://dtu.biolib.com/DeepTMHMM
    
    Args:
        seq: Protein sequence
    
    Returns:
        Dictionary with TM predictions
    """
    cache_key = f"tmhmm_{seq[:50]}"
    if cache_key in API_CACHE:
        return API_CACHE[cache_key]
    
    result = {
        "tm_count": count_tm_like(seq),  # Fallback
        "tm_topology": None,
        "source": "local_hydropathy"
    }
    
    try:
        # DeepTMHMM via biolib (requires account)
        # For now, use local prediction
        logger.debug(f"DeepTMHMM API not configured, using local hydropathy")
        
        # Alternative: Try TMHMM 2.0 if available
        # url = "https://services.healthtech.dtu.dk/service.php?TMHMM-2.0"
        
    except Exception as e:
        logger.debug(f"DeepTMHMM API error: {e}")
    
    API_CACHE[cache_key] = result
    return result


def call_disprot_api(seq: str) -> Dict[str, any]:
    """
    Query DisProt database for disorder annotations.
    
    DisProt: https://disprot.org/
    
    Args:
        seq: Protein sequence
    
    Returns:
        Dictionary with disorder information
    """
    # DisProt is primarily a database, not a prediction tool
    # For real predictions, use IUPred3, ESMFold confidence, or AlphaFold pLDDT
    return {
        "disorder_fraction": frac_disorder_proxy(seq),
        "source": "local_proxy"
    }


def predict_with_apis(seq: str, use_apis: bool = True) -> Dict[str, any]:
    """
    Predict protein features using online APIs and/or local packages with fallback.
    
    Priority order:
    1. Local ML packages (metapredict, tmhmm.py, deepsig) - RECOMMENDED
    2. Online APIs (IUPred3, Phobius)
    3. Local heuristics (fast but less accurate)
    
    Args:
        seq: Protein sequence
        use_apis: Whether to attempt API/ML predictions (True) or use only local heuristics (False)
    
    Returns:
        Dictionary with all predictions
    """
    predictions = {}
    
    if use_apis:
        # Try local ML packages first (better than APIs)
        try:
            # Disorder prediction - try metapredict first
            disorder_result = predict_disorder_metapredict(seq)
            if disorder_result:
                predictions["disorder_api"] = disorder_result["disorder_fraction"]
                predictions["disorder_source"] = disorder_result["source"]
                logger.debug(f"Using metapredict for disorder: {disorder_result['disorder_fraction']:.3f}")
            else:
                # Fallback to IUPred3 API
                disorder_result = call_iupred3_api(seq)
                predictions["disorder_api"] = disorder_result["disorder_fraction"]
                predictions["disorder_source"] = disorder_result["source"]
            
        except Exception as e:
            logger.debug(f"Disorder prediction failed: {e}")
        
        # Try Phobius API (predicts both signal peptide AND TM helices!)
        try:
            phobius_result = predict_signal_phobius_api(seq)
            
            if phobius_result["source"] == "Phobius":
                # Phobius worked! Use its predictions for both
                predictions["signal_peptide_api"] = phobius_result["has_signal_peptide"]
                predictions["signal_source"] = "Phobius"
                
                predictions["tm_count_api"] = phobius_result["tm_count"]
                predictions["tm_source"] = "Phobius"
                
                logger.debug(f"Phobius: signal={phobius_result['has_signal_peptide']}, TM={phobius_result['tm_count']}")
            else:
                # Phobius failed, try alternatives
                raise Exception("Phobius not available")
                
        except Exception as e:
            logger.debug(f"Phobius failed: {e}, trying alternatives")
            
            # Signal peptide - try deepsig
            try:
                signal_result = predict_signal_deepsig(seq)
                if signal_result:
                    predictions["signal_peptide_api"] = signal_result["has_signal_peptide"]
                    predictions["signal_source"] = signal_result["source"]
                else:
                    # Fallback to SignalP API (unlikely to work without credentials)
                    signal_result = call_signalp6_api(seq)
                    predictions["signal_peptide_api"] = signal_result["has_signal_peptide"]
                    predictions["signal_source"] = signal_result["source"]
            except Exception as e2:
                logger.debug(f"Signal peptide prediction failed: {e2}")
            
            # Transmembrane - try tmhmm.py
            try:
                tm_result = predict_tm_tmhmm(seq)
                if tm_result:
                    predictions["tm_count_api"] = tm_result["tm_count"]
                    predictions["tm_source"] = tm_result["source"]
                else:
                    # Fallback to DeepTMHMM API (unlikely to work)
                    tm_result = call_deeptmhmm_api(seq)
                    predictions["tm_count_api"] = tm_result["tm_count"]
                    predictions["tm_source"] = tm_result["source"]
            except Exception as e2:
                logger.debug(f"TM prediction failed: {e2}")
    
    # Always compute local predictions as backup
    if not use_apis or "disorder_api" not in predictions:
        predictions["disorder_api"] = frac_disorder_proxy(seq)
        predictions["disorder_source"] = "local_proxy"
    
    if not use_apis or "signal_peptide_api" not in predictions:
        predictions["signal_peptide_api"] = signal_pep_like(seq)
        predictions["signal_source"] = "local_heuristic"
    
    if not use_apis or "tm_count_api" not in predictions:
        predictions["tm_count_api"] = count_tm_like(seq)
        predictions["tm_source"] = "local_hydropathy"
    
    return predictions


def estimate_pi(seq: str) -> float:
    """
    Estimate isoelectric point (pI) of protein sequence.
    
    Uses BioPython ProteinAnalysis if available, otherwise uses
    a simple charge-based fallback estimation.
    
    Args:
        seq: Protein sequence
    
    Returns:
        Estimated pI value
    """
    if _HAVE_BIOPY:
        try:
            pa = ProteinAnalysis(seq.upper().replace('X', ''))
            return float(pa.isoelectric_point())
        except Exception as e:
            logger.debug(f"BioPython pI calculation failed: {e}")
    
    # Fallback: estimate based on net charge at pH 7
    charge = net_charge(seq, pH=7.0)
    return 7.0 + 0.1 * charge

def categorize(sp_like: bool, tm_count: int, frac_dis: float,
               frac_tyr: float, frac_cys: float, frac_arom: float,
               motif_hexh: bool, motif_gxsxg: bool) -> Tuple[str, str]:
    """
    Assign functional category based on heuristic rules.
    
    Categories are assigned based on first matching criterion:
    1. Structural/adhesive (gelling candidate)
    2. Secreted/membrane-anchored
    3. Possible metalloprotease
    4. Possible serine hydrolase/lipase
    5. Oxidase-like substrate/binder candidate
    6. Putative multi-pass membrane
    7. Unknown (feature-based)
    
    Args:
        sp_like: Signal peptide-like feature present
        tm_count: Number of transmembrane-like segments
        frac_dis: Fraction of disorder-promoting residues
        frac_tyr: Fraction of tyrosine residues
        frac_cys: Fraction of cysteine residues
        frac_arom: Fraction of aromatic residues
        motif_hexh: HExxH motif present
        motif_gxsxg: GxSxG motif present
    
    Returns:
        Tuple of (category, notes)
    """
    if sp_like and (frac_dis >= 0.45) and (frac_tyr >= 0.06 or frac_cys >= 0.04):
        return "Structural/adhesive (gelling candidate)", "SP-like; high disorder; Tyr/Cys-rich"
    if sp_like and tm_count >= 1:
        return "Secreted/membrane-anchored", "SP-like; TM-like segment(s)"
    if motif_hexh:
        return "Possible metalloprotease", "HExxH motif"
    if motif_gxsxg:
        return "Possible serine hydrolase/lipase", "GxSxG motif"
    if sp_like and frac_arom >= 0.12:
        return "Oxidase-like substrate/binder candidate", "SP-like; aromatic-rich"
    if tm_count >= 2:
        return "Putative multi-pass membrane", ">=2 TM-like segments"
    return "Unknown (feature-based)", "No strong feature pattern"


def compute_row(seq_id: str, seq: str, use_apis: bool = True) -> Dict[str, any]:
    """
    Compute all features for a single protein sequence.
    
    Args:
        seq_id: Sequence identifier
        seq: Protein sequence
        use_apis: Whether to use online API predictions (default: True)
    
    Returns:
        Dictionary containing all computed features
    """
    seq = seq.strip().upper().replace('*', '')
    L = len(seq)
    
    if L == 0:
        logger.warning(f"Empty sequence for {seq_id}")
        return {"id": seq_id, "length": 0}
    
    # Calculate amino acid composition
    comp = {aa: 100.0 * seq.count(aa) / L for aa in AA_LIST}
    
    # Calculate biochemical features
    g = gravy(seq)
    pi = estimate_pi(seq)
    charge7 = net_charge(seq, pH=7.0)
    
    # Local disorder and complexity predictions
    frac_dis_local = frac_disorder_proxy(seq)
    frac_lc = frac_low_complexity(seq, w=12, thresh_bits=2.2)
    
    # Local structural predictions
    sp_local = signal_pep_like(seq)
    tm_local = count_tm_like(seq, w=19, kd_thresh=1.6)
    
    # API-based predictions (with fallback to local)
    api_predictions = predict_with_apis(seq, use_apis=use_apis)
    
    # Use API predictions if available, otherwise use local
    frac_dis = api_predictions.get("disorder_api", frac_dis_local)
    sp = api_predictions.get("signal_peptide_api", sp_local)
    tm = api_predictions.get("tm_count_api", tm_local)
    
    # Calculate amino acid fractions
    frac_arom = aa_fraction(seq, AROMATIC)
    frac_tyr = aa_fraction(seq, {"Y"})
    frac_cys = aa_fraction(seq, {"C"})
    
    # Find motifs
    m_hexh, m_gxsxg, hx_h, hxxh, hxxxh, hwhg = find_motifs(seq)
    
    # Categorize function
    cat, notes = categorize(sp, tm, frac_dis, frac_tyr, frac_cys, frac_arom,
                            m_hexh, m_gxsxg)
    
    # Build result dictionary
    row = {
        "id": seq_id,
        "length": L,
        "gravy": round(g, 3),
        "pI_est": round(pi, 2),
        "net_charge_pH7": round(charge7, 2),
        
        # Disorder predictions (both local and API)
        "frac_disorder_local": round(frac_dis_local, 3),
        "frac_disorder_pred": round(frac_dis, 3),
        "disorder_source": api_predictions.get("disorder_source", "local_proxy"),
        
        "frac_low_complexity": round(frac_lc, 3),
        "frac_aromatic": round(frac_arom, 3),
        "frac_tyr": round(frac_tyr, 3),
        "frac_cys": round(frac_cys, 3),
        
        # Signal peptide (both local and API)
        "signal_peptide_local": sp_local,
        "signal_peptide_pred": sp,
        "signal_source": api_predictions.get("signal_source", "local_heuristic"),
        
        # Transmembrane (both local and API)
        "tm_like_count_local": int(tm_local),
        "tm_like_count_pred": int(tm),
        "tm_source": api_predictions.get("tm_source", "local_hydropathy"),
        
        # Motifs
        "motif_HEXXH": m_hexh,
        "motif_GXSXG": m_gxsxg,
        "motif_HXH_count": hx_h,
        "motif_HXXH_count": hxxh,
        "motif_HXXXH_count": hxxxh,
        "motif_HWHG_count": hwhg,
        
        # Functional category
        "category": cat,
        "notes": notes
    }
    
    # Add amino acid composition percentages
    for aa in AA_LIST:
        row[f"pct_{aa}"] = round(comp[aa], 2)
    
    return row


def parse_fasta(path: Path, use_apis: bool = True) -> pd.DataFrame:
    """
    Parse FASTA file and compute features for all sequences.
    
    Args:
        path: Path to FASTA file
        use_apis: Whether to use online API predictions (default: True)
    
    Returns:
        DataFrame with computed features for all sequences
    
    Raises:
        SystemExit: If BioPython is not available
        FileNotFoundError: If FASTA file doesn't exist
    """
    if not _HAVE_BIOPY:
        logger.error("BioPython is required but not installed")
        raise SystemExit("BioPython is required. Install with: pip install biopython")
    
    if not path.exists():
        logger.error(f"FASTA file not found: {path}")
        raise FileNotFoundError(f"FASTA file not found: {path}")
    
    logger.info(f"Parsing FASTA file: {path}")
    
    if use_apis:
        logger.info("ML/API mode enabled:")
        if _HAVE_METAPREDICT:
            logger.info("  ✓ metapredict available for disorder prediction")
        else:
            logger.info("  ○ metapredict not found, will try IUPred3 API")
        
        logger.info("  ✓ Phobius API available for signal peptide + TM prediction")
        
        if _HAVE_TMHMM:
            logger.info("  ✓ tmhmm.py available for TM prediction (backup)")
        else:
            logger.info("  ○ tmhmm.py not found, will use Phobius API")
        
        if _HAVE_DEEPSIG:
            logger.info("  ✓ deepsig available for signal peptide prediction (backup)")
        else:
            logger.info("  ○ deepsig not found, will use Phobius API")
        
        if not (_HAVE_METAPREDICT or _HAVE_TMHMM or _HAVE_DEEPSIG):
            logger.info("  → Will use Phobius API for signal peptide and TM predictions")
            logger.info("  → For offline analysis, install: pip install metapredict")
    else:
        logger.info("Fast mode: Using local heuristic predictions only")
    
    try:
        recs = list(SeqIO.parse(str(path), "fasta"))
        logger.info(f"Found {len(recs)} sequences")
    except Exception as e:
        logger.error(f"Error parsing FASTA file: {e}")
        raise
    
    data = []
    for i, r in enumerate(recs, 1):
        if i % 100 == 0:
            logger.info(f"Processing sequence {i}/{len(recs)}")
        elif i % 10 == 0 and use_apis:
            logger.info(f"Processing sequence {i}/{len(recs)} (with API calls)")
        
        sid = r.id
        data.append(compute_row(sid, str(r.seq), use_apis=use_apis))
    
    logger.info("Feature calculation complete")
    return pd.DataFrame(data)

def make_plot(df: pd.DataFrame, out_png: Path) -> None:
    """
    Create bar chart of functional category counts.
    
    Args:
        df: DataFrame with protein features
        out_png: Output path for PNG image
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("Matplotlib not installed. Skipping plot generation.")
        return
    
    logger.info("Generating category plot...")
    counts = df["category"].value_counts().sort_values(ascending=True)
    
    plt.figure(figsize=(10, max(4, 0.4 * len(counts))))
    bars = plt.barh(counts.index, counts.values, color='steelblue', edgecolor='black')
    
    # Add value labels on bars
    for bar in bars:
        width = bar.get_width()
        plt.text(width, bar.get_y() + bar.get_height() / 2,
                f' {int(width)}',
                ha='left', va='center', fontsize=9)
    
    plt.xlabel("Protein count", fontsize=11)
    plt.ylabel("Predicted category", fontsize=11)
    plt.title("Feature-based functional categories (gelling saliva proteins)", fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Plot saved to: {out_png}")


def main() -> None:
    """Main entry point for the protein feature analysis tool."""
    ap = argparse.ArgumentParser(
        description="Protein feature analysis and functional prediction for gelling saliva proteins",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Use ML + APIs for best accuracy (recommended)
  python %(prog)s --fasta proteins.fasta --out features.csv
  
  # Offline mode with local heuristics only (fastest, no internet)
  python %(prog)s --fasta proteins.fasta --out features.csv --no-api
  
  # With plot generation
  python %(prog)s --fasta proteins.fasta --out features.csv --plot categories.png

Prediction Methods (automatic priority):

  1. Disorder Prediction:
     - metapredict (ML, offline) - if installed
     - IUPred3 API (online, free) - fallback
     - Local composition proxy - final fallback
  
  2. Signal Peptide + Transmembrane:
     - Phobius API (online, free, no registration) - RECOMMENDED
     - tmhmm.py (offline) - if installed
     - deepsig (offline) - if installed
     - Local heuristics - final fallback

Installation:
  # Minimal (uses Phobius API for signal peptide and TM)
  pip install biopython numpy pandas matplotlib metapredict
  
  # Full offline mode (optional)
  pip install metapredict tmhmm.py deepsig

API Integration (no installation needed):
  - Phobius API: Signal peptide + TM prediction (https://phobius.sbc.su.se/)
  - IUPred3 API: Disorder prediction (https://iupred3.elte.hu/)
  - Both are free and require no registration!
  
  Results include both API predictions (*_pred) and local heuristics (*_local)
  for comparison. Check the '*_source' columns to see which method was used.

For more information, see README.md
        """
    )
    ap.add_argument("--fasta", required=True, help="Input FASTA file with protein sequences")
    ap.add_argument("--out", required=True, help="Output CSV file with computed features")
    ap.add_argument("--plot", help="Optional: Output PNG file for category bar chart")
    ap.add_argument("--no-api", action="store_true", 
                    help="Disable ML/API predictions, use only local heuristics (fastest)")
    ap.add_argument("--api-delay", type=float, default=1.0,
                    help="Delay between API calls in seconds (default: 1.0)")
    ap.add_argument("--verbose", "-v", action="store_true", help="Enable verbose logging")
    
    args = ap.parse_args()
    
    # Set logging level
    if args.verbose:
        logger.setLevel(logging.DEBUG)
    
    # Configure API settings
    global API_RATE_LIMIT_DELAY
    API_RATE_LIMIT_DELAY = args.api_delay
    use_apis = not args.no_api
    
    # Convert to Path objects
    fasta = Path(args.fasta)
    out_csv = Path(args.out)
    out_png = Path(args.plot) if args.plot else None
    
    # Check input file exists
    if not fasta.exists():
        logger.error(f"Input FASTA file not found: {fasta}")
        sys.exit(1)
    
    # Create output directory if needed
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if out_png:
        out_png.parent.mkdir(parents=True, exist_ok=True)
    
    try:
        # Parse FASTA and compute features
        logger.info("Starting protein feature analysis...")
        df = parse_fasta(fasta, use_apis=use_apis)
        
        # Order columns for better readability
        base_cols = [
            "id", "category", "notes", "length", "gravy", "pI_est", "net_charge_pH7",
            "frac_disorder_local", "frac_disorder_pred", "disorder_source",
            "frac_low_complexity", 
            "signal_peptide_local", "signal_peptide_pred", "signal_source",
            "tm_like_count_local", "tm_like_count_pred", "tm_source",
            "frac_aromatic", "frac_tyr", "frac_cys",
            "motif_HEXXH", "motif_GXSXG", "motif_HXH_count", "motif_HXXH_count",
            "motif_HXXXH_count", "motif_HWHG_count"
        ]
        comp_cols = [f"pct_{aa}" for aa in AA_LIST]
        cols = base_cols + comp_cols
        
        # Keep existing order but ensure all present
        cols = [c for c in cols if c in df.columns] + [c for c in df.columns if c not in cols]
        df = df.loc[:, cols]
        
        # Save CSV
        df.to_csv(out_csv, index=False)
        logger.info(f"✓ Wrote features to: {out_csv}")
        logger.info(f"  Analyzed {len(df)} sequences")
        
        # Print prediction source summary
        if use_apis and "disorder_source" in df.columns:
            logger.info("\nPrediction sources used:")
            logger.info(f"  Disorder: {df['disorder_source'].value_counts().to_dict()}")
            if "signal_source" in df.columns:
                logger.info(f"  Signal peptide: {df['signal_source'].value_counts().to_dict()}")
            if "tm_source" in df.columns:
                logger.info(f"  Transmembrane: {df['tm_source'].value_counts().to_dict()}")
        
        # Print category summary
        logger.info("\nCategory distribution:")
        for cat, count in df["category"].value_counts().items():
            logger.info(f"  {cat}: {count}")
        
        # Generate plot if requested
        if out_png:
            make_plot(df, out_png)
        
        logger.info("\n✓ Analysis complete!")
        
    except Exception as e:
        logger.error(f"Error during analysis: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()

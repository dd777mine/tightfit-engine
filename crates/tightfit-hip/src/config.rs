//! [tightfit-engine] Single place for engine settings. All `TIGHTFIT_*` keys are described here, in one registry.
//! Lookup order: environment variable, then the settings file (`TIGHTFIT_CONFIG`, otherwise `tightfit.conf` in the current folder),
//! then the registry default. File format: `KEY=value` lines, `#` starts a comment.
//! An unknown `TIGHTFIT_*` key in the environment or file is a startup warning; code asking for an undescribed key panics
//! (so the registry cannot drift from the code).
use std::{collections::HashMap, env::VarError, sync::OnceLock};

/// Key, default value (`""` means unset), description
pub const KEYS: &[(&str, &str, &str)] = &[
    // Model, memory, context
    ("TIGHTFIT_CONFIG", "", "path to the settings file (tightfit.conf by default)"),
    ("TIGHTFIT_MODEL", "", "model folder for q4-server"),
    ("TIGHTFIT_MMPROJ", "", "vision projector (mmproj); empty means look next to the model"),
    ("TIGHTFIT_CTX", "", "context in tokens"),
    ("TIGHTFIT_FAST_CAP", "", "how many bytes to take in the fast memory zone"),
    ("TIGHTFIT_FAST_FROM_GB", "", "physical address in GiB where fast (dual-channel) memory begins; unset means 24.75 (8 + 32 GB)"),
    ("TIGHTFIT_MEMS", "", "memory nodes of the fast zone (cpuset.mems)"),
    ("TIGHTFIT_ZONE", "", "print placement by memory zone"),
    ("TIGHTFIT_HEAT_OUT", "", "where to write expert frequencies"),
    ("TIGHTFIT_EXPERTS", "", "expert frequency file (q4-bench)"),
    // Weight and KV precision
    ("TIGHTFIT_DENSE", "", "dense matrices: 4 | 4a | 5 | 8"),
    ("TIGHTFIT_ROUTER", "", "router matrix type"),
    ("TIGHTFIT_EXACT_BF16", "", "BF16 without requantization"),
    ("TIGHTFIT_K", "8", "bits per KV key of full attention: 8 | 4 (after a Hadamard 256)"),
    ("TIGHTFIT_V", "3", "bits per KV value of full attention: 3 | 4 (after a Hadamard 256)"),
    ("TIGHTFIT_FEW", "", "skip rare attention quads (changes the output)"),
    ("TIGHTFIT_HEAD", "", "output matrix: full means no coarse step"),
    ("TIGHTFIT_CALIB", "", "calibration files for TIGHTFIT_DENSE=4a"),
    // Drafter and sampling
    ("TIGHTFIT_DRAFT", "", "drafter weight type: 4 | 5 | 8"),
    ("TIGHTFIT_WIDTH", "", "draft width"),
    ("TIGHTFIT_FLOOR", "", "draft probability threshold"),
    ("TIGHTFIT_TREE", "", "0 turns the drafter tree off"),
    ("TIGHTFIT_TREE_MAX", "", "maximum number of tree nodes"),
    ("TIGHTFIT_TREE_FLOOR", "", "threshold of the joint branch probability"),
    ("TIGHTFIT_BRANCH_P", "", "tree branching threshold"),
    ("TIGHTFIT_BRANCH_TOP1", "", "top-1 threshold for branching"),
    ("TIGHTFIT_ADAPT", "", "0 means no adaptive width"),
    ("TIGHTFIT_GRAFT", "", "1: suffix graft (experiment)"),
    ("TIGHTFIT_SOFT", "", "soft acceptance (changes the output)"),
    ("TIGHTFIT_SOFT_MIN_P", "", "soft acceptance threshold"),
    ("TIGHTFIT_TEMP", "", "default temperature"),
    // Server and chat cache
    ("TIGHTFIT_HOST", "", "second server address (besides 127.0.0.1)"),
    ("TIGHTFIT_ADMIN", "admin", "administrator login for /admin"),
    ("TIGHTFIT_KEYS", "", "API key file (name:key per line); if set, only the page and /health answer without a key"),
    ("TIGHTFIT_CACHE", "", "GB of RAM for past chats"),
    ("TIGHTFIT_CACHE_DIR", "", "folder of the SSD chat cache"),
    ("TIGHTFIT_CACHE_DISK_GB", "", "SSD cache limit, GB"),
    ("TIGHTFIT_CACHE_TTL_DAYS", "", "SSD cache lifetime, days"),
    ("TIGHTFIT_END", "", "server run time limit"),
    ("TIGHTFIT_PIGGY", "64", "a prompt remainder no longer than this is read in the shared agent batch, 0 turns it off"),
    ("TIGHTFIT_PREEMPT", "20", "agent preemption quantum when slots run out, seconds; 0 means wait for the reply to finish"),
    ("TIGHTFIT_IDLE_S", "60", "after how many idle seconds an extra chat is saved to SSD and closed"),
    ("TIGHTFIT_KEEP", "2", "how many of the freshest chats (besides slot zero) stay open even when idle"),
    ("TIGHTFIT_PARK_GB", "4", "how much state of preempted agents to keep in RAM, GB; the rest goes to SSD in TIGHTFIT_CACHE_DIR"),
    ("TIGHTFIT_MDIAG", "", "q4-multi: diagnostics of the multi-agent batch, for checking only"),
    ("TIGHTFIT_KV_GB", "8", "memory limit for the KV of all chats, GB: attached in 512 KB chunks as history grows"),
    ("TIGHTFIT_NARROW", "64", "largest batch of the narrow quantized path, a multiple of 16; longer ones use wide FP16 tiles"),
    ("TIGHTFIT_VIS_CPU", "", "1 runs the vision encoder on the CPU"),
    ("TIGHTFIT_EFFORT", "", "default reasoning effort"),
    ("TIGHTFIT_EXTREMES", "", "q4-bench: print extreme activations"),
    ("TIGHTFIT_IMAGE_URL", "", "1 downloads http(s) images from image_url (by default only data:)"),
    ("TIGHTFIT_IMAGE_MAX_TOKENS", "", "maximum number of image tokens"),
    ("TIGHTFIT_KL_FILE", "", "q4-bench: file of reference logits for KL"),
    ("TIGHTFIT_NODRAFT", "", "no drafter"),
    // Measurements and debugging
    ("TIGHTFIT_PROF", "", "kernel profile"),
    ("TIGHTFIT_TRAFFIC", "", "decode traffic counter"),
    ("TIGHTFIT_DEBUG", "", "debug output of generation"),
    ("TIGHTFIT_SHOW", "", "how many mismatches a reference check shows"),
    ("TIGHTFIT_RAW", "", "raw output"),
    ("TIGHTFIT_LIKE_LLAMA", "", "reference model: behave like llama.cpp"),
    ("TIGHTFIT_KV4", "", "reference model: 4-bit KV"),
    ("TIGHTFIT_SAMPLE_CHECK", "", "q4-check: sampling check"),
    ("TIGHTFIT_TAP_CHECK", "", "q4-check: drafter features check"),
    ("TIGHTFIT_SOFT_CHECK", "", "q4-check: soft acceptance check"),
    ("TIGHTFIT_TREE_CHECK", "", "q4-check: tree check"),
    ("TIGHTFIT_N_SAMP", "", "q4-check: number of samples"),
    ("TIGHTFIT_CHECK_TEMP", "", "q4-check: temperature"),
];

struct Cfg {
    file: HashMap<String, String>,
    path: Option<String>,
}

fn cfg() -> &'static Cfg {
    static C: OnceLock<Cfg> = OnceLock::new();
    C.get_or_init(|| {
        let named = std::env::var("TIGHTFIT_CONFIG").ok().filter(|p| !p.is_empty());
        let path = named.clone().unwrap_or_else(|| "tightfit.conf".into());
        let mut file = HashMap::new();
        let found = match std::fs::read_to_string(&path) {
            Ok(text) => {
                for (i, line) in text.lines().enumerate() {
                    let line = line.split('#').next().unwrap_or("").trim();
                    if line.is_empty() {
                        continue;
                    }
                    match line.split_once('=') {
                        Some((k, v)) => {
                            file.insert(k.trim().to_string(), v.trim().to_string());
                        }
                        None => eprintln!("[tightfit-engine] {path}:{}: line without '=' skipped", i + 1),
                    }
                }
                true
            }
            Err(e) => {
                if named.is_some() {
                    eprintln!("[tightfit-engine] settings file {path} could not be read: {e}");
                }
                false
            }
        };
        let known = |k: &str| KEYS.iter().any(|x| x.0 == k);
        for k in file.keys().filter(|k| !known(k)) {
            eprintln!("[tightfit-engine] unknown key {k} in {path}");
        }
        for (k, _) in std::env::vars().filter(|(k, _)| k.starts_with("TIGHTFIT_") && !known(k)) {
            eprintln!("[tightfit-engine] unknown variable {k}");
        }
        Cfg { file, path: found.then_some(path) }
    })
}

fn entry(k: &str) -> &'static (&'static str, &'static str, &'static str) {
    KEYS.iter().find(|x| x.0 == k).unwrap_or_else(|| panic!("[tightfit-engine] key {k} is not described in config::KEYS"))
}

/// Value of a key, like `std::env::var`: environment, file, registry default
pub fn var(k: &str) -> Result<String, VarError> {
    let def = entry(k).1;
    if let Ok(v) = std::env::var(k) {
        return Ok(v);
    }
    if let Some(v) = cfg().file.get(k) {
        return Ok(v.clone());
    }
    if def.is_empty() {
        Err(VarError::NotPresent)
    } else {
        Ok(def.to_string())
    }
}

/// Whether the key is set explicitly (environment or file), like `std::env::var_os(..).is_some()`
pub fn is_set(k: &str) -> bool {
    entry(k);
    std::env::var_os(k).is_some() || cfg().file.contains_key(k)
}

/// Number from a key, or `d`
pub fn num<T: std::str::FromStr>(k: &str, d: T) -> T {
    var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

/// The set keys in one line: printed when programs start
pub fn report() -> String {
    let c = cfg();
    let mut set: Vec<String> = KEYS
        .iter()
        .filter_map(|(k, d, _)| {
            let v = var(k).ok()?;
            (is_set(k) || !d.is_empty()).then(|| format!("{k}={v}"))
        })
        .collect();
    set.sort();
    format!("[tightfit-engine] settings ({}): {}", c.path.as_deref().unwrap_or("no file"), set.join(" "))
}

//! Makes sure nets/net.nnue is the net this commit is built with.
//!
//! The net (182 MB) is too big for git, so it is a release asset of the erebus-networks
//! repository. nets/net.sha256 pins it; if nets/net.nnue is missing it is
//! downloaded (with curl) and verified. A different net already there is never
//! overwritten: `scripts/pin-net.sh` pins it instead.

use std::env;
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;
use std::process::Command;

use sha2::{Digest, Sha256};

const NETS_URL: &str = "https://github.com/jshriver/erebus-networks/releases/download/large";

const NET: &str = "nets/net.nnue";
const PIN: &str = "nets/net.sha256";

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed={NET}");
    println!("cargo::rerun-if-changed={PIN}");
    println!("cargo::rerun-if-env-changed=EREBUS_NETS_URL");
    if let Err(e) = ensure_net() {
        for line in e.lines() {
            println!("cargo::error={line}");
        }
    }
}

fn ensure_net() -> Result<(), String> {
    let pin = fs::read_to_string(PIN).map_err(|e| format!("reading {PIN}: {e}"))?;
    let want = pin.trim();
    if want.len() != 64 || !want.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("{PIN} does not hold a SHA-256 checksum"));
    }

    if Path::new(NET).exists() {
        let got = sha256(NET)?;
        return if got == want {
            Ok(())
        } else {
            Err(format!(
                "{NET} ({}) is not the pinned net ({}).\n\
                 To build with it, run scripts/pin-net.sh. To get the pinned net, move it away and build again.",
                &got[..12],
                &want[..12],
            ))
        };
    }

    // Assets are named after their checksum, so older commits keep finding their net.
    let base = env::var("EREBUS_NETS_URL").unwrap_or_else(|_| NETS_URL.into());
    let url = format!("{base}/net-{}.nnue", &want[..12]);
    let part = format!("{NET}.part");
    let result = download(&url, &part).and_then(|()| {
        let got = sha256(&part)?;
        if got != want {
            return Err(format!("checksum mismatch for {url}: expected {want}, got {got}"));
        }
        // Date it like the pin: a file newer than this build would make cargo
        // compile everything again next time.
        let dated = fs::metadata(PIN)
            .and_then(|m| m.modified())
            .and_then(|t| File::options().write(true).open(&part)?.set_modified(t));
        dated.map_err(|e| format!("setting the time of {part}: {e}"))?;
        fs::rename(&part, NET).map_err(|e| format!("renaming {part}: {e}"))
    });
    if result.is_err() {
        let _ = fs::remove_file(&part);
    }
    result
}

fn download(url: &str, to: &str) -> Result<(), String> {
    let out = Command::new("curl")
        .args(["-fsSL", "--retry", "5", "--retry-delay", "5", "-o", to, url])
        .output()
        .map_err(|e| format!("running curl to download the net: {e}"))?;
    if out.status.success() {
        Ok(())
    } else {
        Err(format!("downloading {url} failed: {}", String::from_utf8_lossy(&out.stderr).trim()))
    }
}

fn sha256(path: &str) -> Result<String, String> {
    let mut file = File::open(path).map_err(|e| format!("opening {path}: {e}"))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        match file.read(&mut buf).map_err(|e| format!("reading {path}: {e}"))? {
            0 => break,
            n => hasher.update(&buf[..n]),
        }
    }
    Ok(hasher.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

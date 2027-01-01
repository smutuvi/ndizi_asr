// Persistent stdin/stdout bridge to the tinyasr Rust runtime.
//
// The tinyasr runtime (Zapformer v10 + TDT, .tzf weights) has no Python
// binding, so ndizi_asr talks to it over a pipe. The model is loaded once and
// kept resident; each request is one utterance.
//
// Wire protocol (little endian):
//   request:  u32 n_samples, then n_samples * f32 mono PCM at 16 kHz in [-1, 1]
//             n_samples == 0xFFFFFFFF means "quit"
//   response: one JSON line, {"text": "..."} or {"error": "..."}
//
// usage: tinyasr_bridge <model.tzf> <silero_vad.onnx> [lang] [beam] [threads]

use std::io::{self, BufWriter, Read, Write};

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn read_exact_or_eof(stdin: &mut impl Read, buf: &mut [u8]) -> io::Result<bool> {
    let mut filled = 0;
    while filled < buf.len() {
        match stdin.read(&mut buf[filled..]) {
            Ok(0) => return Ok(false),
            Ok(n) => filled += n,
            Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(true)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let model_path = args
        .next()
        .ok_or("usage: tinyasr_bridge <model.tzf> <silero_vad.onnx> [lang] [beam] [threads]")?;
    let vad_path = args
        .next()
        .ok_or("usage: tinyasr_bridge <model.tzf> <silero_vad.onnx> [lang] [beam] [threads]")?;
    let lang = args.next().unwrap_or_else(|| "sw".to_string());
    let beam: usize = args.next().unwrap_or_else(|| "4".to_string()).parse()?;
    let threads: usize = args.next().unwrap_or_else(|| "4".to_string()).parse()?;

    let mut models = tinyasr::Models::load_file(&model_path, &vad_path)?;
    models.set_threads(threads);

    // Signal readiness so the Python side does not time out during model load.
    let mut out = BufWriter::new(io::stdout());
    writeln!(out, "{{\"ready\":true}}")?;
    out.flush()?;

    let mut stdin = io::stdin();
    let mut header = [0u8; 4];

    loop {
        if !read_exact_or_eof(&mut stdin, &mut header)? {
            break;
        }
        let n = u32::from_le_bytes(header);
        if n == u32::MAX {
            break;
        }
        let mut raw = vec![0u8; (n as usize) * 4];
        if !read_exact_or_eof(&mut stdin, &mut raw)? {
            break;
        }
        let pcm: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        let line = match transcribe(&models, &lang, beam, &pcm) {
            Ok(text) => format!("{{\"text\":\"{}\"}}", json_escape(&text)),
            Err(e) => format!("{{\"error\":\"{}\"}}", json_escape(&e.to_string())),
        };
        writeln!(out, "{}", line)?;
        out.flush()?;
    }
    Ok(())
}

fn transcribe(
    models: &tinyasr::Models,
    lang: &str,
    beam: usize,
    pcm: &[f32],
) -> Result<String, Box<dyn std::error::Error>> {
    // File mode: chunked full-context decoding. tinyasr segments internally
    // with Silero VAD, so there is no 30-second window to work around and no
    // overlap stitching on our side.
    let mut tr = tinyasr::Transcription::new(models, lang, beam)?;
    tr.push(pcm);
    tr.finish();

    let mut text = String::new();
    for words in tr {
        for w in words {
            if !w.join && !text.is_empty() {
                text.push(' ');
            }
            text.push_str(&w.text);
        }
    }
    Ok(text.trim().to_string())
}

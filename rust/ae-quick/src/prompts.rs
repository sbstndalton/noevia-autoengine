//! Deterministic synthetic prompts (ports of ae/bench.py synth_text / g2_prompts) and the 8-item smoke set
//! (the first 8 items of ae/quality.py SMOKE with the same checkers).
use crate::pyrand::PyRandom;

pub const WORDS: &str = "the a an QA-Tester engine river garden window market lantern pilot morning signal copper \
          harbor quiet bright careful measured silver north station paper ladder orchard winter \
          builds carries notices repairs follows records opens gathers explains reaches checks \
          under over beside after before while because although slowly gently clearly often";

pub const TOPICS: [&str; 12] = ["a lighthouse keeper", "a small bakery", "a train station at night", "a mountain village",
    "a robot learning to paint", "a library in the rain", "a ship's navigator", "a desert market",
    "a clockmaker's workshop", "a winter orchard", "a radio operator", "a city garden"];

pub fn synth_text(n_words: usize, seed: u64) -> String {
    let words: Vec<&str> = WORDS.split_whitespace().collect();
    let mut rng = PyRandom::new(seed);
    let (mut out, mut sent): (Vec<String>, Vec<&str>) = (Vec::new(), Vec::new());
    for _ in 0..n_words {
        sent.push(rng.choice(&words));
        if sent.len() >= rng.randint(8, 16) as usize {
            let s = sent.join(" ");
            let mut c = s.chars();
            let first: String = c.next().map(|f| f.to_uppercase().collect()).unwrap_or_default();
            out.push(format!("{first}{}.", c.as_str()));
            sent.clear();
        }
    }
    out.join(" ")
}

pub fn g2_prompts(n: usize) -> Vec<String> {
    let mut rng = PyRandom::new(4242);
    (0..n).map(|i| {
        let t = TOPICS[i % TOPICS.len()];
        match i % 4 {
            0 => format!("Write a short story about {t}. Begin:\n"),
            1 => {
                let (a, b) = (rng.randint(10, 99), rng.randint(10, 99));
                format!("Question: QA-Tester has {a} apples and buys {b} more, then gives away {}. Explain step by step how many remain.\nAnswer:", a / 2)
            }
            2 => format!("def qa_tester_{i}(values):\n    \"\"\"Return the running total of values, used by {t}.\"\"\"\n"),
            _ => format!("Summarise in plain words: {}\nSummary:", synth_text(60, 100 + i as u64)),
        }
    }).collect()
}

/// Short speed prompt (a g2 prompt) and the ~4K-token prefill prompt (bench.measure: 3100 words, seed 7000).
pub fn short_prompt() -> String { g2_prompts(1).remove(0) }
pub fn long_prompt() -> String { format!("{}\nIn one sentence, what is this text about?", synth_text(3100, 7000)) }
pub fn warmup_prompt() -> String { synth_text(40, 900) }

#[derive(Clone, Copy)]
pub enum Check { Contains(&'static str), Word(&'static str), Primes, Json, ThreeUpper }

pub const SMOKE: [(&str, Check); 8] = [
    ("What is 17*23? Answer with just the number.", Check::Word("391")),
    ("Compute (48/6) + 7*3. Answer with just the number.", Check::Word("29")),
    ("List the first five prime numbers separated by commas and nothing else.", Check::Primes),
    ("Reverse the string 'autoengine'. Output only the reversed string.", Check::Contains("enigneotua")),
    ("Return a JSON object with key \"name\" set to \"QA-Tester\" and key \"count\" set to 3. Output only the JSON.", Check::Json),
    ("What does this Python code print?\nprint(sum(i*i for i in range(5)))\nAnswer with just the output.", Check::Word("30")),
    ("Write exactly three words, all in uppercase letters, and nothing else.", Check::ThreeUpper),
    ("What is the chemical symbol for gold? Answer with just the symbol.", Check::Word("Au")),
];

pub fn strip_think(text: &str) -> String {
    let mut t = text.to_string();
    while let (Some(a), Some(b)) = (t.find("<think>"), t.find("</think>")) {
        if b < a { break; }
        t.replace_range(a..b + "</think>".len(), "");
    }
    t.rsplit("</think>").next().unwrap_or("").trim().to_string()
}

/// Regex `\bW\b` (ASCII word characters).
fn has_word(t: &str, w: &str) -> bool {
    let is_w = |c: char| c.is_ascii_alphanumeric() || c == '_';
    t.match_indices(w).any(|(i, m)| {
        !t[..i].chars().next_back().is_some_and(is_w) && !t[i + m.len()..].chars().next().is_some_and(is_w)
    })
}

pub fn check_smoke(i: usize, text: &str) -> bool {
    let t = strip_think(text);
    match SMOKE[i].1 {
        Check::Contains(s) => t.contains(s),
        Check::Word(w) => has_word(&t, w),
        Check::Primes => t.split_whitespace().collect::<String>().contains("2,3,5,7,11"),
        Check::Json => {
            let (Some(a), Some(b)) = (t.find('{'), t.rfind('}')) else { return false };
            if b < a { return false; }
            serde_json::from_str::<serde_json::Value>(&t[a..=b]).map(|o| o["name"] == "QA-Tester" && o["count"] == 3).unwrap_or(false)
        }
        Check::ThreeUpper => {
            let words: Vec<&str> = t.split(|c: char| !(c.is_ascii_alphabetic() || c == '\'')).filter(|w| !w.is_empty()).collect();
            words.len() == 3 && words.iter().all(|w| w.chars().any(|c| c.is_ascii_alphabetic()) && !w.chars().any(|c| c.is_ascii_lowercase()))
        }
    }
}

/// Token-level similarity of two answers (whitespace tokens, think-blocks removed): 1 - edit distance / longer length.
pub fn similarity(a: &str, b: &str) -> f64 {
    let ta: Vec<&str> = a.split_whitespace().collect();
    let tb: Vec<&str> = b.split_whitespace().collect();
    let longest = ta.len().max(tb.len());
    if longest == 0 { return 1.0; }
    let mut prev: Vec<usize> = (0..=tb.len()).collect();
    for (i, x) in ta.iter().enumerate() {
        let mut cur = vec![i + 1];
        for (j, y) in tb.iter().enumerate() {
            cur.push((prev[j] + usize::from(x != y)).min(prev[j + 1] + 1).min(cur[j] + 1));
        }
        prev = cur;
    }
    1.0 - prev[tb.len()] as f64 / longest as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sha256::sha256_hex;

    // Expected values were produced by ae/bench.py (Python random.Random).
    #[test]
    fn synth_text_matches_python() {
        assert_eq!(synth_text(20, 900), "Beside ladder while although gently QA-Tester notices reaches gathers orchard checks.");
        let t = synth_text(3100, 7000);
        assert_eq!(t.len(), 21844);
        assert_eq!(sha256_hex(t.as_bytes()), "4a72bd99dc8e14b6269d345c7b3ba82ed3addb96c1f9e7bfcea18299362b4836");
    }

    #[test]
    fn g2_prompts_match_python() {
        let ps = g2_prompts(8);
        assert_eq!(ps[1], "Question: QA-Tester has 63 apples and buys 26 more, then gives away 31. Explain step by step how many remain.\nAnswer:");
        assert_eq!(ps[2], "def qa_tester_2(values):\n    \"\"\"Return the running total of values, used by a train station at night.\"\"\"\n");
        assert!(ps[3].starts_with("Summarise in plain words: Slowly gently although over before repairs because records market under."));
        assert_eq!(sha256_hex(g2_prompts(24).join("\0").as_bytes()), "8894bc89209e8951017d83d1f516214346f88d738fdcdd7de70b65d370ac9f1c");
    }

    #[test]
    fn smoke_checkers() {
        assert!(check_smoke(0, "391"));
        assert!(!check_smoke(0, "3910"));
        assert!(check_smoke(0, "<think>maybe 12</think>\nThe answer is 391."));
        assert!(!check_smoke(0, "<think>391</think>"));
        assert!(check_smoke(2, "2, 3, 5, 7, 11"));
        assert!(check_smoke(4, "```json\n{\"name\": \"QA-Tester\", \"count\": 3}\n```"));
        assert!(!check_smoke(4, "{\"name\": \"QA-Tester\", \"count\": 4}"));
        assert!(check_smoke(6, "ONE TWO THREE") && !check_smoke(6, "ONE TWO") && !check_smoke(6, "One TWO THREE"));
        assert!(check_smoke(7, "Au") && !check_smoke(7, "Aun") && !check_smoke(7, "au"));
        assert!(!check_smoke(3, ""));
    }

    #[test]
    fn similarity_levels() {
        assert_eq!(similarity("a b c", "a b c"), 1.0);
        assert_eq!(similarity("", ""), 1.0);
        assert!((similarity("a b c d e f g h i j", "a b c d e f g h i x") - 0.9).abs() < 1e-9);
        assert!(similarity("391", "the cat sat") < 0.5);
    }
}

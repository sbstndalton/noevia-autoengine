//! Which path a verify batch takes through the sink (`AE_VERIFY_MODE`, VBATCH.md steps 2 and 3).
//!
//! * `rows` (default, also unset or empty): step 2, the layer runs as `ntok` one-token sink runs in row order.
//! * `union`: step 3, one grouped run of the layer: each expert of the rows' union is read once (RAM-cache
//!   admission as decode), the tier's VRAM-held experts are computed on the GPU for every row (step 5's lane).
//!
//! Anything else is an error the caller reports; it then keeps `rows`.

/// Step 2: row by row.
pub const MODE_ROWS: i32 = 0;
/// Step 3: one grouped run of the union.
pub const MODE_UNION: i32 = 1;

/// The mode of an `AE_VERIFY_MODE` value (`None`: unset). ASCII case and surrounding blanks are ignored.
/// `Err(())` for an unknown value.
pub fn verify_mode(value: Option<&str>) -> Result<i32, ()> {
    let Some(v) = value else { return Ok(MODE_ROWS) };
    match v.trim().to_ascii_lowercase().as_str() {
        "" | "rows" => Ok(MODE_ROWS),
        "union" => Ok(MODE_UNION),
        _ => Err(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values() {
        assert_eq!(verify_mode(None), Ok(MODE_ROWS));
        assert_eq!(verify_mode(Some("")), Ok(MODE_ROWS));
        assert_eq!(verify_mode(Some("rows")), Ok(MODE_ROWS));
        assert_eq!(verify_mode(Some(" Union ")), Ok(MODE_UNION));
        assert_eq!(verify_mode(Some("UNION")), Ok(MODE_UNION));
        assert_eq!(verify_mode(Some("grouped")), Err(()));
        assert_eq!(verify_mode(Some("1")), Err(()));
    }
}

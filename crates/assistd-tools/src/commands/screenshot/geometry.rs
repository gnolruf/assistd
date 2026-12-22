//! Window and monitor geometry formatted for the capture binary's `-g`
//! flag, the monitor's parsed from xrandr output.

use assistd_wm::Rect;

/// Find `monitor` in `xrandr --listmonitors` output and return its
/// geometry as maim's `WxH+X+Y`, matching the trailing connector name.
pub(super) fn parse_xrandr_monitor_geom(listing: &str, monitor: &str) -> Option<String> {
    for line in listing.lines() {
        if !line.starts_with(|c: char| c.is_whitespace() || c.is_ascii_digit()) {
            continue;
        }
        let trimmed = line.trim();
        let name = trimmed.split_whitespace().next_back()?;
        if name != monitor {
            continue;
        }
        for token in trimmed.split_whitespace() {
            if let Some(geom) = strip_xrandr_geom_token(token) {
                return Some(geom);
            }
        }
    }
    None
}

/// Reduce an xrandr geometry token `<w>/<wmm>x<h>/<hmm>±<x>±<y>` to
/// maim's `<w>x<h>±<x>±<y>`.
fn strip_xrandr_geom_token(token: &str) -> Option<String> {
    let (lhs, after_x) = token.split_once('x')?;
    let (w_with_mm, _) = lhs.split_once('/')?;
    let w: u32 = w_with_mm.parse().ok()?;
    let h_end = after_x.find(['+', '-']).filter(|i| *i > 0)?;
    let (h_with_mm, _) = after_x[..h_end].split_once('/')?;
    let h: u32 = h_with_mm.parse().ok()?;
    let offsets = &after_x[h_end..];
    let y_start = offsets[1..].find(['+', '-'])? + 1;
    let (x_part, y_part) = offsets.split_at(y_start);
    x_part.parse::<i32>().ok()?;
    y_part.parse::<i32>().ok()?;
    Some(format!("{w}x{h}{x_part}{y_part}"))
}

/// `rect` as grim's `X,Y WxH`.
pub(super) fn grim_region(rect: Rect) -> String {
    format!("{},{} {}x{}", rect.x, rect.y, rect.width, rect.height)
}

/// `rect` as maim's `WxH+X+Y`, each offset carrying its sign.
pub(super) fn maim_region(rect: Rect) -> String {
    format!("{}x{}{:+}{:+}", rect.width, rect.height, rect.x, rect.y)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The second monitor sits past 1920 on x; only the primary has `*`.
    const XRANDR_DUAL: &str = "Monitors: 2\n \
        0: +*eDP-1 1920/300x1080/180+0+0  eDP-1\n \
        1: +DP-2 2560/600x1440/340+1920+0  DP-2\n";

    #[test]
    fn regions_carry_a_negative_offset_in_the_form_each_tool_takes() {
        let left_of_primary = Rect {
            x: -1920,
            y: 40,
            width: 800,
            height: 600,
        };
        assert_eq!(grim_region(left_of_primary), "-1920,40 800x600");
        assert_eq!(maim_region(left_of_primary), "800x600-1920+40");
    }

    #[test]
    fn parse_xrandr_picks_the_named_monitor() {
        let cases = [
            ("eDP-1", Some("1920x1080+0+0")),
            ("DP-2", Some("2560x1440+1920+0")),
            ("VGA-1", None),
        ];
        for (monitor, expected) in cases {
            assert_eq!(
                parse_xrandr_monitor_geom(XRANDR_DUAL, monitor).as_deref(),
                expected,
                "{monitor}"
            );
        }
    }

    #[test]
    fn strip_xrandr_geom_token_handles_negative_offsets() {
        assert_eq!(
            strip_xrandr_geom_token("1920/598x1080/336-1920+0").as_deref(),
            Some("1920x1080-1920+0")
        );
    }
}

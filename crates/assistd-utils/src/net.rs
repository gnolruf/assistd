//! Telling public internet addresses from loopback, private, link-local,
//! on-link and reserved ones, and resolving names to only the addresses a caller accepts.

use std::error::Error;
use std::io;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};

use reqwest::dns::{Addrs, Name, Resolve, Resolving};

/// IPv4 ranges that are not globally routable unicast, as (network, prefix length).
const NON_PUBLIC_V4: [(Ipv4Addr, u32); 13] = [
    (Ipv4Addr::new(0, 0, 0, 0), 8),
    (Ipv4Addr::new(10, 0, 0, 0), 8),
    (Ipv4Addr::new(100, 64, 0, 0), 10),
    (Ipv4Addr::new(127, 0, 0, 0), 8),
    (Ipv4Addr::new(169, 254, 0, 0), 16),
    (Ipv4Addr::new(172, 16, 0, 0), 12),
    (Ipv4Addr::new(192, 0, 0, 0), 24),
    (Ipv4Addr::new(192, 0, 2, 0), 24),
    (Ipv4Addr::new(192, 168, 0, 0), 16),
    (Ipv4Addr::new(198, 18, 0, 0), 15),
    (Ipv4Addr::new(198, 51, 100, 0), 24),
    (Ipv4Addr::new(203, 0, 113, 0), 24),
    (Ipv4Addr::new(224, 0, 0, 0), 3),
];

/// Longest host name accepted, in bytes.
pub const MAX_HOST_NAME_BYTES: usize = 253;

const GLOBAL_UNICAST_V6: (Ipv6Addr, u32) = (Ipv6Addr::new(0x2000, 0, 0, 0, 0, 0, 0, 0), 3);

const DOCUMENTATION_V6: (Ipv6Addr, u32) = (Ipv6Addr::new(0x2001, 0xdb8, 0, 0, 0, 0, 0, 0), 32);

/// Teredo tunnels reach an obfuscated IPv4 client behind a relay, so the real target is unknowable.
const TEREDO_V6: (Ipv6Addr, u32) = (Ipv6Addr::new(0x2001, 0, 0, 0, 0, 0, 0, 0), 32);

/// 6to4 addresses carry the IPv4 endpoint in bits 16..48.
const SIX_TO_FOUR_V6: (Ipv6Addr, u32) = (Ipv6Addr::new(0x2002, 0, 0, 0, 0, 0, 0, 0), 16);

/// The kernel's IPv6 routes, which hold every on-link prefix even where the
/// interface's own address is a /128.
const IPV6_ROUTES: &str = "/proc/net/ipv6_route";

/// Where the kernel describes each network interface, in a directory named after it.
const INTERFACES: &str = "/sys/class/net";

/// Shortest prefix taken for a local link. A shorter route without a gateway
/// carries internet traffic.
const SHORTEST_LINK_PREFIX_V6: u32 = 32;

/// `RTF_GATEWAY` of `linux/route.h`: the route goes through a router.
const ROUTE_VIA_GATEWAY: u32 = 0x0002;

/// `RTF_REJECT` of `linux/route.h`: the route refuses its traffic.
const ROUTE_REJECTS: u32 = 0x0200;

/// `RTF_LOCAL` and `RTF_ANYCAST` of `linux/ipv6_route.h`: this machine answers at the address.
const ROUTE_TO_SELF: u32 = 0x8010_0000;

/// `IFF_POINTOPOINT` of `linux/if.h`: a tunnel or serial link, whose routes never have a gateway.
const INTERFACE_POINT_TO_POINT: u32 = 0x0010;

/// A destination was refused because it is not on the public internet.
#[derive(Debug, thiserror::Error)]
pub enum NonPublic {
    #[error("{0} is not a public address")]
    Address(IpAddr),
    #[error("{0} resolves only to non-public addresses")]
    Name(String),
}

/// How a route without a gateway reaches its destination.
#[derive(Debug, PartialEq, Eq)]
enum OnLink<'a> {
    ThisMachine,
    Neighbour { interface: &'a str },
}

impl OnLink<'_> {
    fn is_local(&self) -> bool {
        match self {
            Self::ThisMachine => true,
            Self::Neighbour { interface } => !is_point_to_point(interface),
        }
    }
}

/// Resolves names with the system resolver, keeping only addresses `reachable` accepts.
#[derive(Debug, Clone, Copy)]
pub struct FilteredResolver {
    pub reachable: fn(IpAddr) -> bool,
}

impl Resolve for FilteredResolver {
    fn resolve(&self, name: Name) -> Resolving {
        let reachable = self.reachable;
        Box::pin(async move {
            let addrs = reachable_addrs(name.as_str(), 0, reachable).await?;
            Ok(Box::new(addrs.into_iter()) as Addrs)
        })
    }
}

/// The addresses `host` resolves to with the system resolver that
/// `reachable` accepts, with `port`; [`NonPublic::Name`] when there are none.
pub async fn reachable_addrs(
    host: &str,
    port: u16,
    reachable: fn(IpAddr) -> bool,
) -> io::Result<Vec<SocketAddr>> {
    let addrs: Vec<SocketAddr> = tokio::net::lookup_host((host, port))
        .await?
        .filter(|addr| reachable(addr.ip()))
        .collect();
    if addrs.is_empty() {
        return Err(io::Error::other(NonPublic::Name(host.to_string())));
    }
    Ok(addrs)
}

/// `host` trimmed and lowercased when that is a host name: ASCII letters, digits, `-` and
/// `.`, in labels of 1 to 63 bytes that neither start nor end with `-`, at most
/// [`MAX_HOST_NAME_BYTES`] in all.
pub fn normalized_host_name(host: &str) -> Option<String> {
    let lowered = host.trim().to_ascii_lowercase();
    let label_ok = |label: &str| {
        (1..=63).contains(&label.len())
            && !label.starts_with('-')
            && !label.ends_with('-')
            && label
                .bytes()
                .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
    };
    (lowered.len() <= MAX_HOST_NAME_BYTES && lowered.split('.').all(label_ok)).then_some(lowered)
}

/// Whether `err` failed because the host resolves only to addresses a [`FilteredResolver`] refused.
pub fn is_non_public(err: &reqwest::Error) -> bool {
    std::iter::successors(Some(err as &dyn Error), |&e| e.source()).any(|e| {
        matches!(
            e.downcast_ref::<io::Error>().and_then(io::Error::get_ref),
            Some(inner) if inner.is::<NonPublic>()
        )
    })
}

/// Whether `ip` is globally routable and, for IPv6, on none of this machine's
/// own links. An IPv6 address is not public when the routes are unreadable.
pub fn is_public(ip: IpAddr) -> bool {
    is_globally_routable(ip)
        && match ip {
            IpAddr::V4(_) => true,
            IpAddr::V6(v6) => !is_on_link(v6),
        }
}

/// Whether `ip` is in a globally routable unicast range, wherever this machine
/// is. An IPv4 address embedded in an IPv6 one is judged by the IPv4 rules.
pub fn is_globally_routable(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_routable_v4(v4),
        IpAddr::V6(v6) => embedded_v4(v6).map_or_else(|| is_routable_v6(v6), is_routable_v4),
    }
}

fn is_routable_v4(ip: Ipv4Addr) -> bool {
    !NON_PUBLIC_V4.iter().any(|&range| in_v4_prefix(ip, range))
}

fn in_v4_prefix(ip: Ipv4Addr, (network, prefix_len): (Ipv4Addr, u32)) -> bool {
    let mask = u32::MAX << (32 - prefix_len);
    u32::from(ip) & mask == u32::from(network)
}

fn embedded_v4(ip: Ipv6Addr) -> Option<Ipv4Addr> {
    ip.to_ipv4_mapped().or_else(|| {
        let [_, _, a, b, c, d, ..] = ip.octets();
        in_v6_prefix(ip, SIX_TO_FOUR_V6).then(|| Ipv4Addr::new(a, b, c, d))
    })
}

fn is_routable_v6(ip: Ipv6Addr) -> bool {
    in_v6_prefix(ip, GLOBAL_UNICAST_V6)
        && !in_v6_prefix(ip, DOCUMENTATION_V6)
        && !in_v6_prefix(ip, TEREDO_V6)
}

fn is_on_link(ip: Ipv6Addr) -> bool {
    match std::fs::read_to_string(IPV6_ROUTES) {
        Ok(routes) => routes
            .lines()
            .filter_map(|route| on_link(route, ip))
            .any(|link| link.is_local()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => true,
        Err(e) => {
            tracing::warn!("cannot read {IPV6_ROUTES}, so {ip} counts as local: {e}");
            true
        }
    }
}

/// How one `/proc/net/ipv6_route` line reaches `ip`, when it does so without a gateway.
fn on_link(route: &str, ip: Ipv6Addr) -> Option<OnLink<'_>> {
    let mut fields = route.split_ascii_whitespace();
    let network = u128::from_str_radix(fields.next()?, 16).ok()?;
    let prefix_len = u32::from_str_radix(fields.next()?, 16).ok()?;
    let flags = u32::from_str_radix(fields.nth(6)?, 16).ok()?;
    let interface = fields.next()?;
    let reaches_ip = flags & (ROUTE_VIA_GATEWAY | ROUTE_REJECTS) == 0
        && (SHORTEST_LINK_PREFIX_V6..=128).contains(&prefix_len)
        && in_v6_prefix(ip, (Ipv6Addr::from(network), prefix_len));
    reaches_ip.then_some(if flags & ROUTE_TO_SELF == 0 {
        OnLink::Neighbour { interface }
    } else {
        OnLink::ThisMachine
    })
}

/// False when the kernel does not say, so that the interface counts as a local link.
fn is_point_to_point(interface: &str) -> bool {
    std::fs::read_to_string(format!("{INTERFACES}/{interface}/flags"))
        .ok()
        .and_then(|flags| u32::from_str_radix(flags.trim().trim_start_matches("0x"), 16).ok())
        .is_some_and(|flags| flags & INTERFACE_POINT_TO_POINT != 0)
}

fn in_v6_prefix(ip: Ipv6Addr, (network, prefix_len): (Ipv6Addr, u32)) -> bool {
    let mask = u128::MAX << (128 - prefix_len);
    u128::from(ip) & mask == u128::from(network)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routable_addresses_are_told_from_reserved_ones() {
        let cases: [(&str, bool); 26] = [
            ("1.1.1.1", true),
            ("8.8.8.8", true),
            ("100.63.255.255", true),
            ("172.32.0.1", true),
            ("0.0.0.0", false),
            ("127.0.0.1", false),
            ("10.1.2.3", false),
            ("100.64.0.1", false),
            ("169.254.169.254", false),
            ("172.31.255.255", false),
            ("192.168.1.1", false),
            ("198.18.0.1", false),
            ("224.0.0.1", false),
            ("255.255.255.255", false),
            ("2606:4700:4700::1111", true),
            ("::ffff:8.8.8.8", true),
            ("::1", false),
            ("::", false),
            ("::ffff:127.0.0.1", false),
            ("fd00::1", false),
            ("fe80::1", false),
            ("2001:db8::1", false),
            ("2002:808:808::1", true),
            ("2002:7f00:1::", false),
            ("2002:a9fe:a9fe::1", false),
            ("2001:0:4136:e378:8000:63bf:3fff:fdd2", false),
        ];
        for (addr, routable) in cases {
            assert_eq!(
                is_globally_routable(addr.parse().unwrap()),
                routable,
                "{addr}"
            );
        }
    }

    #[test]
    fn addresses_on_a_link_are_told_from_routed_ones() {
        const ROUTES: &str = "\
26001700000000010000000000000000 40 00000000000000000000000000000000 00 00000000000000000000000000000000 00000130 00000002 00000000 00400001    wlan0
26001700000000020000000000000000 40 00000000000000000000000000000000 00 fe80000000000000a699a8fffea4dff2 00000130 00000001 00000000 00400003    wlan0
26001700000000030000000000000000 40 00000000000000000000000000000000 00 00000000000000000000000000000000 ffffffff 00000001 00000000 00200200       lo
20000000000000000000000000000000 03 00000000000000000000000000000000 00 00000000000000000000000000000000 00000400 00000001 00000000 00000001      wg0
00000000000000000000000000000000 00 00000000000000000000000000000000 00 fe80000000000000a699a8fffea4dff2 00000258 00000001 00000000 00000003    wlan0
2a010000000000000000000000000007 80 00000000000000000000000000000000 00 00000000000000000000000000000000 00000000 00000002 00000000 80200001     eth0
26064700000000000000000000000000 20 00000000000000000000000000000000 00 00000000000000000000000000000000 00000400 00000001 00000000 00000001      wg0
26064700000000000000000000000009 80 00000000000000000000000000000000 00 00000000000000000000000000000000 00000000 00000002 00000000 80200001      wg0
";
        let wlan0 = || OnLink::Neighbour { interface: "wlan0" };
        let wg0 = || OnLink::Neighbour { interface: "wg0" };
        let cases = [
            ("2600:1700:0:1::1", vec![wlan0()]),
            ("2600:1700:0:1:ffff:ffff:ffff:ffff", vec![wlan0()]),
            ("2a01::7", vec![OnLink::ThisMachine]),
            ("2a01::8", vec![]),
            ("2600:1700:0:2::1", vec![]),
            ("2600:1700:0:3::1", vec![]),
            ("2606:4700::1", vec![wg0()]),
            ("2606:4700::9", vec![wg0(), OnLink::ThisMachine]),
        ];
        for (addr, expected) in cases {
            let ip = addr.parse().unwrap();
            let links: Vec<_> = ROUTES.lines().filter_map(|r| on_link(r, ip)).collect();
            assert_eq!(links, expected, "{addr}");
        }
    }
}

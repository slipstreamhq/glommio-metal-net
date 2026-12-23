//! Reusable, `#![forbid(unsafe_code)]` bare-metal IPv4/DHCPv4 + MSI-X async
//! reactor network stack ([`MetalNetStack`]), multi-queue RSS pool
//! ([`MetalNetPool`], [`SharedIpConfig`]), and zero-copy UDP datagram socket
//! ([`MetalUdpSocket`]) over [`MetalNetSmoltcp`], [`smoltcp`], and
//! [`glommio_metal_runtime`].
//!
//! Encapsulates:
//! - `smoltcp::iface::Interface` + `SocketSet` lifecycle with SPDK-style RX/TX
//!   doorbell coalescing (`begin_batch` / `commit_batch`)
//! - Primary DHCPv4 lease acquisition, renewal, and optional static IPv4
//!   fallback, broadcast lock-free via [`SharedIpConfig`] to secondary per-core
//!   RSS stacks ([`MetalNetWorkerSpec`])
//! - First-class zero-copy UDP datagram I/O ([`MetalUdpSocket`]) for gossip,
//!   DNS, RPC, and bare-metal QUIC transports
//! - Race-free MSI-X NAPI interrupt arm/disarm and reactor parking via
//!   [`glommio_metal_runtime::wait_for_device_irq`] (with automatic RAII
//!   disarm on cancellation and clean poll-mode fallback when MSI-X is absent)

#![forbid(unsafe_code)]

use alloc::{collections::BTreeMap, sync::Arc, vec, vec::Vec};
use core::{
    cell::Cell,
    fmt,
    future::Future,
    pin::Pin,
    sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering},
    task::{Context, Poll},
    time::Duration,
};

use glommio_metal_runtime::{
    DeviceIrqWait, MetalReceiver, MetalRecvFuture, MetalSender, device_irq_count, metal_channel,
    now, sleep, timeout, wait_for_device_irq, yield_now,
};
use smoltcp::{
    iface::{
        Config as IfaceConfig, Interface, PollIngressSingleResult, PollResult, SocketHandle,
        SocketSet,
    },
    phy::{self, Device, DeviceCapabilities, Medium},
    socket::{
        dhcpv4::{self, Event as DhcpEvent},
        udp::{
            self, BindError as UdpBindError, PacketBuffer as UdpPacketBuffer,
            PacketMetadata as UdpPacketMetadata, SendError as UdpSendError,
        },
    },
    time::Instant as SmolInstant,
    wire::{
        EthernetAddress, IpAddress, IpCidr, IpEndpoint, Ipv4Address, Ipv4Cidr, Ipv6Address,
        Ipv6Cidr,
    },
};

use glommio_metal_drivers::IoTopologyPlan;

use crate::net_smoltcp::MetalNetSmoltcp;

/// Default per-datagram buffer budget used by [`MetalUdpSocket::bind`].
pub const DEFAULT_UDP_DATAGRAM_BYTES: usize = 1536;

/// Maximum Ethernet frames drained per [`MetalNetStack::poll_ingress`] pass so
/// heavy RX bursts interleave cleanly with application reads and TX replies.
const MAX_INGRESS_BURST: usize = 64;

/// Maximum `smoltcp` egress passes per [`MetalNetStack::flush_egress`] call so
/// multi-datagram UDP bursts and multi-segment TCP/TLS responses drain in one
/// coalesced TX doorbell write.
const MAX_EGRESS_BURST: usize = 64;

/// Number of lock-free peer ARP `(IPv4, MAC)` entries shared across RSS cores.
const SHARED_ARP_SLOTS: usize = 8;

#[inline]
const fn pack_mac_valid(mac: [u8; 6]) -> u64 {
    (1u64 << 48)
        | (mac[0] as u64)
        | ((mac[1] as u64) << 8)
        | ((mac[2] as u64) << 16)
        | ((mac[3] as u64) << 24)
        | ((mac[4] as u64) << 32)
        | ((mac[5] as u64) << 40)
}

#[inline]
const fn unpack_mac_valid(packed: u64) -> Option<[u8; 6]> {
    if (packed & (1u64 << 48)) == 0 {
        return None;
    }
    Some([
        packed as u8,
        (packed >> 8) as u8,
        (packed >> 16) as u8,
        (packed >> 24) as u8,
        (packed >> 32) as u8,
        (packed >> 40) as u8,
    ])
}

/// Derives the RFC 4291 modified EUI-64 IPv6 link-local address (`fe80::/64`)
/// from a 6-byte Ethernet MAC address.
#[inline]
#[must_use]
pub const fn eui64_link_local(mac: [u8; 6]) -> Ipv6Address {
    Ipv6Address::from_octets([
        0xFE,
        0x80,
        0,
        0,
        0,
        0,
        0,
        0,
        mac[0] ^ 0x02,
        mac[1],
        mac[2],
        0xFF,
        0xFE,
        mac[3],
        mac[4],
        mac[5],
    ])
}

/// Derives an RFC 4862 SLAAC IPv6 unicast address by combining the top 64 bits
/// of `prefix` with the modified EUI-64 interface identifier of `mac`.
#[inline]
#[must_use]
pub const fn eui64_slaac_address(prefix: Ipv6Address, mac: [u8; 6]) -> Ipv6Address {
    let p = prefix.octets();
    Ipv6Address::from_octets([
        p[0],
        p[1],
        p[2],
        p[3],
        p[4],
        p[5],
        p[6],
        p[7],
        mac[0] ^ 0x02,
        mac[1],
        mac[2],
        0xFF,
        0xFE,
        mac[3],
        mac[4],
        mac[5],
    ])
}

/// Optional static IPv6 configuration applied immediately at boot (bypassing SLAAC).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StaticIpv6Config {
    /// Static IPv6 address and prefix length (for example `fd00::10/64`).
    pub cidr: Ipv6Cidr,
    /// Optional default IPv6 gateway (typically the router's link-local address).
    pub gateway: Option<Ipv6Address>,
}

/// Parsed RFC 4861 ICMPv6 Router Advertisement summary used for SLAAC.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlaacRouterAdvert {
    /// Source link-local IPv6 address of the advertising router.
    pub router: Ipv6Address,
    /// Advertised default router lifetime in seconds (`0` means do not use as default router).
    pub router_lifetime_secs: u16,
    /// First autonomous (`A = 1`) `/64` non-link-local prefix option advertised, if any.
    pub prefix: Option<Ipv6Cidr>,
}

/// Builds a 70-byte Ethernet + IPv6 + ICMPv6 Router Solicitation frame
/// (`fe80::eui64 -> ff02::2`, hop limit `255`, Source Link-Layer Address option)
/// conforming to RFC 4861 §4.1 and RFC 8200 §8.1.
#[must_use]
pub fn build_icmpv6_router_solicit(src_mac: [u8; 6]) -> [u8; 70] {
    let mut f = [0u8; 70];
    // Ethernet header: multicast MAC for ff02::2 (`33:33:00:00:00:02`), EtherType 0x86DD.
    f[0..6].copy_from_slice(&[0x33, 0x33, 0x00, 0x00, 0x00, 0x02]);
    f[6..12].copy_from_slice(&src_mac);
    f[12] = 0x86;
    f[13] = 0xDD;

    // IPv6 header (40 bytes at 14..54): version 6, payload_len 16, Next Header 58, Hop Limit 255.
    f[14] = 0x60;
    f[18..20].copy_from_slice(&16u16.to_be_bytes());
    f[20] = 58; // ICMPv6
    f[21] = 255; // Mandatory RFC 4861 hop limit
    let src_ip = eui64_link_local(src_mac).octets();
    let dst_ip = [0xFF, 0x02, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x02];
    f[22..38].copy_from_slice(&src_ip);
    f[38..54].copy_from_slice(&dst_ip);

    // ICMPv6 Router Solicitation (16 bytes at 54..70): Type 133, Code 0, SLLA option.
    f[54] = 133;
    f[55] = 0;
    // Option Type 1 (Source Link-Layer Address), Length 1 (8 bytes), MAC.
    f[62] = 1;
    f[63] = 1;
    f[64..70].copy_from_slice(&src_mac);

    // RFC 8200 §8.1 ICMPv6 checksum over IPv6 pseudo-header + ICMPv6 payload.
    let mut sum = 16u32 + 58u32;
    let mut off = 22usize;
    while off < 54 {
        sum += u32::from(u16::from_be_bytes([f[off], f[off + 1]]));
        off += 2;
    }
    off = 54;
    while off < 70 {
        sum += u32::from(u16::from_be_bytes([f[off], f[off + 1]]));
        off += 2;
    }
    while (sum >> 16) != 0 {
        sum = (sum & 0xFFFF) + (sum >> 16);
    }
    let csum = !(sum as u16);
    f[56..58].copy_from_slice(&csum.to_be_bytes());
    f
}

/// Validates and parses an incoming Ethernet + IPv6 + ICMPv6 Router Advertisement
/// frame per RFC 4861 §6.1.2, extracting the router link-local address, lifetime,
/// and first autonomous `/64` prefix option.
#[must_use]
pub fn parse_icmpv6_router_advert(frame: &[u8]) -> Option<SlaacRouterAdvert> {
    if frame.len() < 14 + 40 + 16 {
        return None;
    }
    if frame[12] != 0x86 || frame[13] != 0xDD {
        return None;
    }
    if (frame[14] >> 4) != 6 || frame[20] != 58 || frame[21] != 255 {
        return None;
    }
    let payload_len = usize::from(u16::from_be_bytes([frame[18], frame[19]]));
    if payload_len < 16 || 54 + payload_len > frame.len() {
        return None;
    }
    // RFC 4861 §6.1.2: RA source address MUST be link-local (`fe80::/10`).
    if frame[22] != 0xFE || (frame[23] & 0xC0) != 0x80 {
        return None;
    }
    // ICMPv6 Type 134 (Router Advertisement), Code 0.
    if frame[54] != 134 || frame[55] != 0 {
        return None;
    }
    let mut src_octets = [0u8; 16];
    src_octets.copy_from_slice(&frame[22..38]);
    let router = Ipv6Address::from_octets(src_octets);
    let router_lifetime_secs = u16::from_be_bytes([frame[60], frame[61]]);

    let end = 54 + payload_len;
    let mut off = 54 + 16;
    let mut prefix: Option<Ipv6Cidr> = None;
    while off + 2 <= end {
        let opt_type = frame[off];
        let opt_len_units = usize::from(frame[off + 1]);
        if opt_len_units == 0 {
            return None;
        }
        let opt_bytes = opt_len_units * 8;
        if off + opt_bytes > end {
            return None;
        }
        // Prefix Information Option (Type 3, Length 4 = 32 bytes).
        if prefix.is_none() && opt_type == 3 && opt_bytes == 32 {
            let prefix_len = frame[off + 2];
            let flags = frame[off + 3];
            let valid_lifetime = u32::from_be_bytes([
                frame[off + 4],
                frame[off + 5],
                frame[off + 6],
                frame[off + 7],
            ]);
            // Autonomous flag (`0x40`), `/64` prefix, non-zero valid lifetime.
            if (flags & 0x40) != 0 && prefix_len == 64 && valid_lifetime > 0 {
                let mut p_octets = [0u8; 16];
                p_octets.copy_from_slice(&frame[off + 16..off + 32]);
                let p_addr = Ipv6Address::from_octets(p_octets);
                if !p_addr.is_unspecified()
                    && !p_addr.is_multicast()
                    && !p_addr.is_unicast_link_local()
                {
                    prefix = Some(Ipv6Cidr::new(p_addr, prefix_len));
                }
            }
        }
        off += opt_bytes;
    }

    Some(SlaacRouterAdvert {
        router,
        router_lifetime_secs,
        prefix,
    })
}

#[inline]
const fn split_ipv6_u64(addr: Ipv6Address) -> (u64, u64) {
    let b = addr.octets();
    let hi = u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
    let lo = u64::from_be_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]);
    (hi, lo)
}

#[inline]
const fn join_ipv6_u64(hi: u64, lo: u64) -> Ipv6Address {
    let h = hi.to_be_bytes();
    let l = lo.to_be_bytes();
    Ipv6Address::from_octets([
        h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], l[0], l[1], l[2], l[3], l[4], l[5], l[6],
        l[7],
    ])
}

/// Lock-free single-writer / multi-reader IPv4/IPv6 configuration plus peer ARP
/// table shared between Core 0's DHCPv4/SLAAC primary [`MetalNetStack`] and secondary
/// per-core RSS [`MetalNetStack`] workers in [`MetalNetPool`].
///
/// Uses even/odd seqlock version counters for IPv4 and IPv6 lease updates and atomic
/// peer `(IPv4, MAC)` slots so L2 ARP replies that RSS routes exclusively to
/// Queue 0 propagate lock-free to all secondary RSS `smoltcp` stacks.
#[derive(Debug)]
pub struct SharedIpConfig {
    version: AtomicU64,
    has_ip: AtomicBool,
    ipv4_be: AtomicU32,
    prefix_len: AtomicU8,
    has_gateway: AtomicBool,
    gateway_be: AtomicU32,
    has_dns: AtomicBool,
    dns_be: AtomicU32,
    ipv6_version: AtomicU64,
    has_ipv6: AtomicBool,
    ipv6_hi: AtomicU64,
    ipv6_lo: AtomicU64,
    ipv6_prefix_len: AtomicU8,
    has_ipv6_gateway: AtomicBool,
    ipv6_gateway_hi: AtomicU64,
    ipv6_gateway_lo: AtomicU64,
    arp_version: AtomicU64,
    arp_next: AtomicU8,
    arp_ip: [AtomicU32; SHARED_ARP_SLOTS],
    arp_mac: [AtomicU64; SHARED_ARP_SLOTS],
}

impl Default for SharedIpConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl SharedIpConfig {
    /// Creates an unconfigured [`SharedIpConfig`].
    pub const fn new() -> Self {
        Self {
            version: AtomicU64::new(0),
            has_ip: AtomicBool::new(false),
            ipv4_be: AtomicU32::new(0),
            prefix_len: AtomicU8::new(0),
            has_gateway: AtomicBool::new(false),
            gateway_be: AtomicU32::new(0),
            has_dns: AtomicBool::new(false),
            dns_be: AtomicU32::new(0),
            ipv6_version: AtomicU64::new(0),
            has_ipv6: AtomicBool::new(false),
            ipv6_hi: AtomicU64::new(0),
            ipv6_lo: AtomicU64::new(0),
            ipv6_prefix_len: AtomicU8::new(0),
            has_ipv6_gateway: AtomicBool::new(false),
            ipv6_gateway_hi: AtomicU64::new(0),
            ipv6_gateway_lo: AtomicU64::new(0),
            arp_version: AtomicU64::new(0),
            arp_next: AtomicU8::new(0),
            arp_ip: [
                AtomicU32::new(0),
                AtomicU32::new(0),
                AtomicU32::new(0),
                AtomicU32::new(0),
                AtomicU32::new(0),
                AtomicU32::new(0),
                AtomicU32::new(0),
                AtomicU32::new(0),
            ],
            arp_mac: [
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ],
        }
    }

    /// Publishes an `(ip, mac)` L2 neighbor mapping learned from an incoming
    /// ARP or subnet-local IPv4 frame, returning `true` if the shared table
    /// changed. Zero atomic writes occur when the exact mapping is already cached.
    pub fn publish_arp(&self, ip: Ipv4Address, mac: [u8; 6]) -> bool {
        let ip_be = u32::from_be_bytes(ip.octets());
        if ip_be == 0 || (mac[0] & 1) != 0 || mac == [0; 6] {
            return false;
        }
        let packed = pack_mac_valid(mac);
        let mut empty_idx: Option<usize> = None;
        for i in 0..SHARED_ARP_SLOTS {
            let cur_mac = self.arp_mac[i].load(Ordering::Acquire);
            if cur_mac == 0 {
                if empty_idx.is_none() {
                    empty_idx = Some(i);
                }
                continue;
            }
            if self.arp_ip[i].load(Ordering::Relaxed) == ip_be {
                if cur_mac == packed {
                    return false;
                }
                self.arp_mac[i].store(packed, Ordering::Release);
                self.arp_version.fetch_add(1, Ordering::Release);
                return true;
            }
        }
        let slot = empty_idx.unwrap_or_else(|| {
            usize::from(self.arp_next.fetch_add(1, Ordering::Relaxed)) % SHARED_ARP_SLOTS
        });
        // Clear validity bit while updating IP, then publish valid MAC + version.
        self.arp_mac[slot].store(0, Ordering::Release);
        self.arp_ip[slot].store(ip_be, Ordering::Relaxed);
        self.arp_mac[slot].store(packed, Ordering::Release);
        self.arp_version.fetch_add(1, Ordering::Release);
        true
    }

    /// Monotonic version counter incremented whenever any shared ARP entry changes.
    #[inline]
    pub fn arp_version(&self) -> u64 {
        self.arp_version.load(Ordering::Acquire)
    }

    /// Returns `(arp_version, entries, count)` of all currently valid cached
    /// `(Ipv4Address, [u8; 6])` peer mappings without locking.
    pub fn arp_snapshot(&self) -> (u64, [(Ipv4Address, [u8; 6]); SHARED_ARP_SLOTS], usize) {
        let ver = self.arp_version.load(Ordering::Acquire);
        let mut out = [(Ipv4Address::UNSPECIFIED, [0u8; 6]); SHARED_ARP_SLOTS];
        let mut count = 0usize;
        for i in 0..SHARED_ARP_SLOTS {
            let m1 = self.arp_mac[i].load(Ordering::Acquire);
            if let Some(mac) = unpack_mac_valid(m1) {
                let ip_be = self.arp_ip[i].load(Ordering::Relaxed);
                let m2 = self.arp_mac[i].load(Ordering::Acquire);
                if m1 == m2 && ip_be != 0 {
                    out[count] = (Ipv4Address::from_octets(ip_be.to_be_bytes()), mac);
                    count += 1;
                }
            }
        }
        (ver, out, count)
    }

    /// Publishes an active IPv4 CIDR and optional default gateway from Core 0.
    pub fn publish(&self, cidr: Ipv4Cidr, gateway: Option<Ipv4Address>) {
        // Odd version marks write-in-progress.
        self.version.fetch_add(1, Ordering::Release);
        self.ipv4_be.store(
            u32::from_be_bytes(cidr.address().octets()),
            Ordering::Relaxed,
        );
        self.prefix_len.store(cidr.prefix_len(), Ordering::Relaxed);
        match gateway {
            Some(gw) => {
                self.gateway_be
                    .store(u32::from_be_bytes(gw.octets()), Ordering::Relaxed);
                self.has_gateway.store(true, Ordering::Relaxed);
            }
            None => {
                self.has_gateway.store(false, Ordering::Relaxed);
            }
        }
        self.has_ip.store(true, Ordering::Relaxed);
        // Even version publishes the consistent snapshot.
        self.version.fetch_add(1, Ordering::Release);
    }

    /// Publishes an optional primary DNSv4 server learned via DHCPv4 or fallback.
    pub fn publish_dns(&self, dns: Option<Ipv4Address>) {
        match dns {
            Some(ip) => {
                self.dns_be
                    .store(u32::from_be_bytes(ip.octets()), Ordering::Relaxed);
                self.has_dns.store(true, Ordering::Release);
            }
            None => {
                self.has_dns.store(false, Ordering::Release);
            }
        }
    }

    /// Returns the currently published primary DNSv4 server, if any.
    pub fn dns_server(&self) -> Option<Ipv4Address> {
        if self.has_dns.load(Ordering::Acquire) {
            Some(Ipv4Address::from_octets(
                self.dns_be.load(Ordering::Relaxed).to_be_bytes(),
            ))
        } else {
            None
        }
    }

    /// Clears the published IPv4 configuration (for example on DHCP deconfigure).
    pub fn clear(&self) {
        self.version.fetch_add(1, Ordering::Release);
        self.has_ip.store(false, Ordering::Relaxed);
        self.has_gateway.store(false, Ordering::Relaxed);
        self.has_dns.store(false, Ordering::Release);
        self.version.fetch_add(1, Ordering::Release);
    }

    /// Current seqlock version (even when stable).
    #[inline]
    pub fn version(&self) -> u64 {
        self.version.load(Ordering::Acquire)
    }

    /// Reads a consistent `(version, Option<(Ipv4Cidr, Option<Ipv4Address>)>)`
    /// snapshot without locking.
    pub fn snapshot(&self) -> (u64, Option<(Ipv4Cidr, Option<Ipv4Address>)>) {
        loop {
            let v1 = self.version.load(Ordering::Acquire);
            if (v1 & 1) != 0 {
                core::hint::spin_loop();
                continue;
            }
            let has_ip = self.has_ip.load(Ordering::Relaxed);
            let ip_val = if has_ip {
                let ip =
                    Ipv4Address::from_octets(self.ipv4_be.load(Ordering::Relaxed).to_be_bytes());
                let prefix = self.prefix_len.load(Ordering::Relaxed);
                let gw = if self.has_gateway.load(Ordering::Relaxed) {
                    Some(Ipv4Address::from_octets(
                        self.gateway_be.load(Ordering::Relaxed).to_be_bytes(),
                    ))
                } else {
                    None
                };
                Some((Ipv4Cidr::new(ip, prefix), gw))
            } else {
                None
            };
            let v2 = self.version.load(Ordering::Acquire);
            if v1 == v2 {
                return (v1, ip_val);
            }
            core::hint::spin_loop();
        }
    }

    /// Publishes an active global/ULA IPv6 CIDR and optional default gateway from Core 0.
    pub fn publish_ipv6(&self, cidr: Ipv6Cidr, gateway: Option<Ipv6Address>) {
        self.ipv6_version.fetch_add(1, Ordering::Release);
        let (hi, lo) = split_ipv6_u64(cidr.address());
        self.ipv6_hi.store(hi, Ordering::Relaxed);
        self.ipv6_lo.store(lo, Ordering::Relaxed);
        self.ipv6_prefix_len
            .store(cidr.prefix_len(), Ordering::Relaxed);
        match gateway {
            Some(gw) => {
                let (ghi, glo) = split_ipv6_u64(gw);
                self.ipv6_gateway_hi.store(ghi, Ordering::Relaxed);
                self.ipv6_gateway_lo.store(glo, Ordering::Relaxed);
                self.has_ipv6_gateway.store(true, Ordering::Relaxed);
            }
            None => {
                self.has_ipv6_gateway.store(false, Ordering::Relaxed);
            }
        }
        self.has_ipv6.store(true, Ordering::Relaxed);
        self.ipv6_version.fetch_add(1, Ordering::Release);
    }

    /// Clears the published global/ULA IPv6 configuration.
    pub fn clear_ipv6(&self) {
        self.ipv6_version.fetch_add(1, Ordering::Release);
        self.has_ipv6.store(false, Ordering::Relaxed);
        self.has_ipv6_gateway.store(false, Ordering::Relaxed);
        self.ipv6_version.fetch_add(1, Ordering::Release);
    }

    /// Current IPv6 seqlock version (even when stable).
    #[inline]
    pub fn ipv6_version(&self) -> u64 {
        self.ipv6_version.load(Ordering::Acquire)
    }

    /// Reads a consistent `(version, Option<(Ipv6Cidr, Option<Ipv6Address>)>)`
    /// snapshot without locking.
    pub fn ipv6_snapshot(&self) -> (u64, Option<(Ipv6Cidr, Option<Ipv6Address>)>) {
        loop {
            let v1 = self.ipv6_version.load(Ordering::Acquire);
            if (v1 & 1) != 0 {
                core::hint::spin_loop();
                continue;
            }
            let val = if self.has_ipv6.load(Ordering::Relaxed) {
                let addr = join_ipv6_u64(
                    self.ipv6_hi.load(Ordering::Relaxed),
                    self.ipv6_lo.load(Ordering::Relaxed),
                );
                let prefix = self.ipv6_prefix_len.load(Ordering::Relaxed);
                let gw = if self.has_ipv6_gateway.load(Ordering::Relaxed) {
                    Some(join_ipv6_u64(
                        self.ipv6_gateway_hi.load(Ordering::Relaxed),
                        self.ipv6_gateway_lo.load(Ordering::Relaxed),
                    ))
                } else {
                    None
                };
                Some((Ipv6Cidr::new(addr, prefix), gw))
            } else {
                None
            };
            let v2 = self.ipv6_version.load(Ordering::Acquire);
            if v1 == v2 {
                return (v1, val);
            }
            core::hint::spin_loop();
        }
    }
}

/// Optional static IPv4 configuration applied if DHCPv4 does not lease an
/// address within [`Self::after`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StaticFallbackIpv4 {
    /// Static IPv4 address and prefix length.
    pub cidr: Ipv4Cidr,
    /// Optional default IPv4 gateway.
    pub gateway: Option<Ipv4Address>,
    /// Uptime elapsed before applying the static fallback.
    pub after: Duration,
}

impl StaticFallbackIpv4 {
    /// QEMU user-mode SLIRP default (`10.0.2.15/24`, gateway `10.0.2.2`, after `3s`).
    #[inline]
    pub const fn qemu_slirp() -> Self {
        Self {
            cidr: Ipv4Cidr::new(Ipv4Address::new(10, 0, 2, 15), 24),
            gateway: Some(Ipv4Address::new(10, 0, 2, 2)),
            after: Duration::from_secs(3),
        }
    }
}

/// Reusable per-connection idle and Slowloris timeout budgets (in milliseconds).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConnTimeoutConfig {
    /// Maximum time allowed for a TLS 1.3 handshake to complete (default `5_000` ms).
    pub tls_handshake_ms: u64,
    /// Maximum time allowed for a client to deliver complete HTTP request headers
    /// before Slowloris eviction (default `5_000` ms).
    pub http_header_ms: u64,
    /// Maximum time allowed for a stalled client to drain a queued HTTP response
    /// (default `10_000` ms).
    pub write_stall_ms: u64,
    /// Maximum idle period with zero RX/TX activity on an upgraded WebSocket
    /// before closing the connection (default `60_000` ms).
    pub ws_idle_ms: u64,
}

impl Default for ConnTimeoutConfig {
    fn default() -> Self {
        Self {
            tls_handshake_ms: 5_000,
            http_header_ms: 5_000,
            write_stall_ms: 10_000,
            ws_idle_ms: 60_000,
        }
    }
}

/// Default adaptive NAPI busy-poll window after network packet activity before
/// arming MSI-X interrupts and halting (`250 µs`).
///
/// Eliminates KVM `HLT` VM-exits and MSI-X interrupt storms during active load
/// bursts while dropping back to 0% idle CPU via `STI; HLT` when traffic stops.
pub const DEFAULT_BUSY_POLL_WINDOW: Duration = Duration::from_micros(250);

/// Configures a `smoltcp` TCP socket for low-latency server operation:
/// disables Nagle's algorithm (`TCP_NODELAY`) and disables the 10 ms delayed
/// ACK timer so small HTTP/RPC responses flush without artificial stalls.
#[inline]
pub fn configure_low_latency_tcp(sock: &mut smoltcp::socket::tcp::Socket<'_>) {
    sock.set_nagle_enabled(false);
    sock.set_ack_delay(None);
}

/// Default bounded cross-core capacity (`256` frames, ~384 KiB worst-case) for
/// steering cross-core client/control frames between RSS NIC queues.
pub const RSS_STEER_QUEUE_CAP: usize = 256;

/// Default inclusive IANA dynamic/ephemeral TCP/UDP client port range (`49_152..=65_535`).
pub const DEFAULT_EPHEMERAL_PORT_RANGE: (u16, u16) = (49_152, 65_535);

/// Policy defining which inbound IPv4 frames arriving on any RSS NIC queue must
/// be intercepted *before* the local `smoltcp` stack sees them (preventing
/// spurious TCP RST / ICMP Port Unreachable) and steered lock-free to the
/// owning core's [`MetalNetStack`].
///
/// When [`Self::partition_ephemeral_ports`] is enabled (the default in
/// [`Self::default_client_steering`]), [`MetalNetPool::from_devices`] splits
/// [`Self::client_ephemeral_range`] into `Q` disjoint contiguous port slices so
/// **every** RSS core (`0..Q`) can open outbound PostgreSQL, S3, DNS, and HTTP
/// client connections directly without routing outbound I/O through Core 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RssSteerConfig {
    /// Steer inbound IPv4 UDP packets addressed to port `68` (DHCPv4 replies)
    /// to Core 0. Defaults to `true`.
    pub steer_dhcp_client: bool,
    /// Optional inclusive `(start, end)` destination port range for outbound
    /// TCP/UDP client sockets (default `49_152..=65_535`).
    pub client_ephemeral_range: Option<(u16, u16)>,
    /// Partition `client_ephemeral_range` into disjoint contiguous slices across
    /// all `Q` active RSS cores (`0..Q`) so AP RSS cores can drive outbound
    /// client sockets directly. When `false`, all ephemeral replies steer to Core 0.
    pub partition_ephemeral_ports: bool,
    /// Up to 4 additional IPv4/IPv6 UDP destination ports steered to Core 0 (for
    /// example cluster SWIM `:7946`, Raft `:7947`, or QUIC mux). `0` entries are ignored.
    pub extra_udp_ports: [u16; 4],
    /// Up to 4 additional IPv4/IPv6 TCP destination ports steered to Core 0 (for
    /// example 1-port `TcpMux` / `MtlsMux` cluster peer sockets). `0` entries are ignored.
    pub extra_tcp_ports: [u16; 4],
}

impl Default for RssSteerConfig {
    fn default() -> Self {
        Self::default_client_steering()
    }
}

impl RssSteerConfig {
    /// Default RSS steering covering DHCPv4 (`udp/68`), ICMPv6 Router Advertisements,
    /// and per-core partitioned ephemeral client ports (`tcp+udp/49152..=65535`).
    #[inline]
    #[must_use]
    pub const fn default_client_steering() -> Self {
        Self {
            steer_dhcp_client: true,
            client_ephemeral_range: Some(DEFAULT_EPHEMERAL_PORT_RANGE),
            partition_ephemeral_ports: true,
            extra_udp_ports: [0; 4],
            extra_tcp_ports: [0; 4],
        }
    }

    /// Configures up to 4 additional IPv4/IPv6 UDP destination ports steered to Core 0.
    #[inline]
    #[must_use]
    pub const fn with_extra_udp_ports(mut self, ports: [u16; 4]) -> Self {
        self.extra_udp_ports = ports;
        self
    }

    /// Configures up to 4 additional IPv4/IPv6 TCP destination ports steered to Core 0.
    #[inline]
    #[must_use]
    pub const fn with_extra_tcp_ports(mut self, ports: [u16; 4]) -> Self {
        self.extra_tcp_ports = ports;
        self
    }

    /// Controls whether `client_ephemeral_range` is partitioned across all `Q`
    /// RSS cores (`true`, default) or routed exclusively to Core 0 (`false`).
    #[inline]
    #[must_use]
    pub const fn with_partitioned_ephemeral_ports(mut self, enabled: bool) -> Self {
        self.partition_ephemeral_ports = enabled;
        self
    }

    /// Computes the disjoint inclusive ephemeral port slice owned by `core_id`
    /// (`0..num_cores`) inside `range`.
    ///
    /// Exact inverse of [`Self::owner_core_for_port`]: every port in `range`
    /// maps to exactly one core with zero gaps and zero overlap.
    #[inline]
    #[must_use]
    pub const fn ephemeral_range_for_core(
        range: (u16, u16),
        core_id: usize,
        num_cores: usize,
    ) -> (u16, u16) {
        let (start, end) = range;
        if num_cores <= 1 || start >= end {
            return (start, end);
        }
        let total = (end as usize) - (start as usize) + 1;
        let clamped_core = if core_id >= num_cores {
            num_cores - 1
        } else {
            core_id
        };
        let stride = total / num_cores;
        if stride == 0 {
            let p = start.saturating_add(clamped_core as u16);
            let clamped_p = if p > end { end } else { p };
            return (clamped_p, clamped_p);
        }
        let c_start = (start as usize) + clamped_core * stride;
        let c_end = if clamped_core + 1 == num_cores {
            end as usize
        } else {
            c_start + stride - 1
        };
        (c_start as u16, c_end as u16)
    }

    /// Resolves which RSS core (`0..num_cores`) owns outbound ephemeral `port`
    /// inside `range`, returning `None` if `port` lies outside `range`.
    #[inline]
    #[must_use]
    pub const fn owner_core_for_port(
        range: (u16, u16),
        port: u16,
        num_cores: usize,
    ) -> Option<usize> {
        let (start, end) = range;
        if port < start || port > end {
            return None;
        }
        if num_cores <= 1 {
            return Some(0);
        }
        let total = (end as usize) - (start as usize) + 1;
        let offset = (port as usize) - (start as usize);
        let stride = total / num_cores;
        if stride == 0 {
            let idx = if offset >= num_cores {
                num_cores - 1
            } else {
                offset
            };
            return Some(idx);
        }
        let idx = offset / stride;
        Some(if idx >= num_cores { num_cores - 1 } else { idx })
    }

    /// Classifies raw Ethernet `frame` in O(1) without allocating, returning
    /// `true` if it matches any steered control or ephemeral client rule.
    #[inline]
    #[must_use]
    pub fn should_steer(&self, frame: &[u8]) -> bool {
        classify_steer_target(
            frame,
            self.steer_dhcp_client,
            self.client_ephemeral_range,
            self.extra_udp_ports,
            self.extra_tcp_ports,
            self.partition_ephemeral_ports,
            1,
        )
        .is_some()
    }
}

#[inline]
fn pack_udp_ports(ports: [u16; 4]) -> u64 {
    u64::from(ports[0])
        | (u64::from(ports[1]) << 16)
        | (u64::from(ports[2]) << 32)
        | (u64::from(ports[3]) << 48)
}

#[inline]
fn unpack_udp_ports(packed: u64) -> [u16; 4] {
    [
        (packed & 0xFFFF) as u16,
        ((packed >> 16) & 0xFFFF) as u16,
        ((packed >> 32) & 0xFFFF) as u16,
        ((packed >> 48) & 0xFFFF) as u16,
    ]
}

#[inline]
fn pack_ephemeral_range(range: Option<(u16, u16)>) -> u32 {
    match range {
        Some((start, end)) if start > 0 && start <= end => (u32::from(start) << 16) | u32::from(end),
        _ => 0,
    }
}

#[inline]
fn unpack_ephemeral_range(packed: u32) -> Option<(u16, u16)> {
    if packed == 0 {
        None
    } else {
        Some(((packed >> 16) as u16, (packed & 0xFFFF) as u16))
    }
}

/// Pure O(1) Ethernet/(IPv4|IPv6)/L4 packet classifier returning the owning RSS
/// core index (`Some(core_id)`) for DHCPv4, ICMPv6 Router Advertisements,
/// control-plane UDP/TCP ports, and client ephemeral replies, or `None` for
/// regular local server-port traffic.
#[inline]
pub(crate) fn classify_steer_target(
    frame: &[u8],
    steer_dhcp_client: bool,
    client_ephemeral_range: Option<(u16, u16)>,
    extra_udp_ports: [u16; 4],
    extra_tcp_ports: [u16; 4],
    partition_ephemeral_ports: bool,
    num_cores: usize,
) -> Option<usize> {
    if frame.len() < 14 {
        return None;
    }
    let etype = u16::from_be_bytes([frame[12], frame[13]]);
    let (proto, l4) = match etype {
        0x0800 => {
            if frame.len() < 14 + 20 + 4 {
                return None;
            }
            let ver_ihl = frame[14];
            if (ver_ihl >> 4) != 4 {
                return None;
            }
            let ihl = usize::from(ver_ihl & 0x0F) * 4;
            if ihl < 20 || 14 + ihl + 4 > frame.len() {
                return None;
            }
            // Non-initial IPv4 fragments do not carry an L4 destination port header.
            let frag_off = u16::from_be_bytes([frame[20], frame[21]]) & 0x1FFF;
            if frag_off != 0 {
                return None;
            }
            (frame[23], 14 + ihl)
        }
        0x86DD => {
            if frame.len() < 14 + 40 + 4 || (frame[14] >> 4) != 6 {
                return None;
            }
            let next_hdr = frame[20];
            // Steer ICMPv6 Router Advertisements (Type 134) to Core 0 for SLAAC.
            if next_hdr == 58 && frame[54] == 134 {
                return Some(0);
            }
            (next_hdr, 14 + 40)
        }
        _ => return None,
    };

    if proto != 6 && proto != 17 {
        return None;
    }
    let dst_port = u16::from_be_bytes([frame[l4 + 2], frame[l4 + 3]]);

    if proto == 17 {
        if etype == 0x0800 && steer_dhcp_client && dst_port == 68 {
            return Some(0);
        }
        if dst_port != 0 && extra_udp_ports.contains(&dst_port) {
            return Some(0);
        }
    } else if proto == 6 && dst_port != 0 && extra_tcp_ports.contains(&dst_port) {
        return Some(0);
    }
    if let Some(range) = client_ephemeral_range
        && dst_port >= range.0
        && dst_port <= range.1
    {
        if partition_ephemeral_ports && num_cores > 1 {
            return RssSteerConfig::owner_core_for_port(range, dst_port, num_cores);
        }
        return Some(0);
    }
    None
}

/// Lock-free shared RSS steering filter & telemetry shared across all active
/// RSS cores (`0..Q`).
///
/// Allows Core 0 to update steered UDP/TCP control-plane ports atomically after
/// loading runtime boot configuration (for example IMDSv2 `user_data`), while
/// routing per-core partitioned outbound client ephemeral replies directly to
/// their owning core (`0..Q`).
#[derive(Debug)]
pub struct SharedRssSteer {
    steer_dhcp_client: AtomicBool,
    ephemeral_packed: AtomicU32,
    partition_ephemeral_ports: AtomicBool,
    num_cores: AtomicUsize,
    extra_udp_packed: AtomicU64,
    extra_tcp_packed: AtomicU64,
    steered_frames: AtomicU64,
    steered_drops: AtomicU64,
}

impl SharedRssSteer {
    /// Creates a new [`SharedRssSteer`] initialized from `config` (single-core
    /// view until paired with [`Self::with_core_count`] or [`MetalNetPool`]).
    #[must_use]
    pub fn new(config: RssSteerConfig) -> Self {
        Self::with_core_count(config, 1)
    }

    /// Creates a new [`SharedRssSteer`] initialized from `config` across
    /// `num_cores` active RSS queues (`>= 1`).
    #[must_use]
    pub fn with_core_count(config: RssSteerConfig, num_cores: usize) -> Self {
        Self {
            steer_dhcp_client: AtomicBool::new(config.steer_dhcp_client),
            ephemeral_packed: AtomicU32::new(pack_ephemeral_range(config.client_ephemeral_range)),
            partition_ephemeral_ports: AtomicBool::new(config.partition_ephemeral_ports),
            num_cores: AtomicUsize::new(num_cores.max(1)),
            extra_udp_packed: AtomicU64::new(pack_udp_ports(config.extra_udp_ports)),
            extra_tcp_packed: AtomicU64::new(pack_udp_ports(config.extra_tcp_ports)),
            steered_frames: AtomicU64::new(0),
            steered_drops: AtomicU64::new(0),
        }
    }

    /// Number of active RSS queues participating in steering (`>= 1`).
    #[inline]
    #[must_use]
    pub fn core_count(&self) -> usize {
        self.num_cores.load(Ordering::Acquire).max(1)
    }

    /// Returns the disjoint inclusive ephemeral port range owned by `core_id`.
    #[inline]
    #[must_use]
    pub fn ephemeral_range_for_core(&self, core_id: usize) -> (u16, u16) {
        let range = unpack_ephemeral_range(self.ephemeral_packed.load(Ordering::Acquire))
            .unwrap_or(DEFAULT_EPHEMERAL_PORT_RANGE);
        if self.partition_ephemeral_ports.load(Ordering::Acquire) {
            RssSteerConfig::ephemeral_range_for_core(range, core_id, self.core_count())
        } else {
            range
        }
    }

    /// Atomically updates the steered extra IPv4/IPv6 UDP destination ports across
    /// all RSS cores.
    #[inline]
    pub fn set_extra_udp_ports(&self, ports: [u16; 4]) {
        self.extra_udp_packed
            .store(pack_udp_ports(ports), Ordering::Release);
    }

    /// Atomically updates the steered extra IPv4/IPv6 TCP destination ports across
    /// all RSS cores.
    #[inline]
    pub fn set_extra_tcp_ports(&self, ports: [u16; 4]) {
        self.extra_tcp_packed
            .store(pack_udp_ports(ports), Ordering::Release);
    }

    /// Atomically updates the steered client ephemeral TCP/UDP port range.
    #[inline]
    pub fn set_client_ephemeral_range(&self, range: Option<(u16, u16)>) {
        self.ephemeral_packed
            .store(pack_ephemeral_range(range), Ordering::Release);
    }

    /// Classifies raw Ethernet `frame`, returning `Some(owner_core)` if the
    /// packet belongs to a specific RSS core (`0..Q`), or `None` if it is
    /// regular server-port traffic belonging to whichever core received it.
    #[inline]
    #[must_use]
    pub fn target_core(&self, frame: &[u8]) -> Option<usize> {
        let dhcp = self.steer_dhcp_client.load(Ordering::Relaxed);
        let eph = unpack_ephemeral_range(self.ephemeral_packed.load(Ordering::Acquire));
        let udp = unpack_udp_ports(self.extra_udp_packed.load(Ordering::Acquire));
        let tcp = unpack_udp_ports(self.extra_tcp_packed.load(Ordering::Acquire));
        let part = self.partition_ephemeral_ports.load(Ordering::Acquire);
        let cores = self.num_cores.load(Ordering::Acquire).max(1);
        classify_steer_target(frame, dhcp, eph, udp, tcp, part, cores)
    }

    /// Returns `true` if raw Ethernet `frame` matches any steering rule.
    #[inline]
    #[must_use]
    pub fn should_steer(&self, frame: &[u8]) -> bool {
        self.target_core(frame).is_some()
    }

    /// Total frames successfully steered across RSS cores.
    #[inline]
    #[must_use]
    pub fn steered_frames(&self) -> u64 {
        self.steered_frames.load(Ordering::Relaxed)
    }

    /// Total steered frames dropped because the bounded cross-core channel was full.
    #[inline]
    #[must_use]
    pub fn steered_drops(&self) -> u64 {
        self.steered_drops.load(Ordering::Relaxed)
    }

    #[inline]
    fn record_steered(&self) {
        self.steered_frames.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    fn record_drop(&self) {
        self.steered_drops.fetch_add(1, Ordering::Relaxed);
    }
}

/// Configuration for [`MetalNetStack`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NetStackConfig {
    /// Entropy seed mixed into `smoltcp`'s TCP ISN and ephemeral port RNG.
    pub random_seed: u64,
    /// Device IRQ slot (`0..64`) bound to the NIC's MSI-X RX route. Defaults to `0`.
    pub irq_slot: u8,
    /// Optional static IPv4 fallback if DHCPv4 does not answer in time.
    pub fallback_ipv4: Option<StaticFallbackIpv4>,
    /// Optional static global/ULA IPv6 address applied immediately at boot.
    pub static_ipv6: Option<StaticIpv6Config>,
    /// Enable ICMPv6 Router Solicitation / Router Advertisement SLAAC on Core 0
    /// (defaults to `true`; skipped when `static_ipv6` is configured).
    pub enable_ipv6_slaac: bool,
    /// Maximum sleep interval when running on a NIC without MSI-X interrupts.
    pub poll_fallback_interval: Duration,
    /// Adaptive NAPI busy-poll window after observed RX/TX activity before
    /// parking into MSI-X / `HLT`. Set to `Duration::ZERO` to park immediately.
    pub busy_poll_window: Duration,
    /// Optional multi-queue RSS steering configuration routing Core 0's
    /// DHCPv4, outbound client replies, and control-plane UDP/TCP datagrams from
    /// secondary RSS queues back to Core 0.
    pub rss_steer: Option<RssSteerConfig>,
}

impl Default for NetStackConfig {
    fn default() -> Self {
        Self {
            random_seed: 0x5A5A_A5A5_1234_5678,
            irq_slot: 0,
            fallback_ipv4: Some(StaticFallbackIpv4::qemu_slirp()),
            static_ipv6: None,
            enable_ipv6_slaac: true,
            poll_fallback_interval: Duration::from_millis(2),
            busy_poll_window: DEFAULT_BUSY_POLL_WINDOW,
            rss_steer: None,
        }
    }
}

impl NetStackConfig {
    /// Creates a [`NetStackConfig`] seeded with `random_seed` and bound to `irq_slot`.
    #[inline]
    pub const fn new(random_seed: u64, irq_slot: u8) -> Self {
        Self {
            random_seed,
            irq_slot,
            fallback_ipv4: Some(StaticFallbackIpv4::qemu_slirp()),
            static_ipv6: None,
            enable_ipv6_slaac: true,
            poll_fallback_interval: Duration::from_millis(2),
            busy_poll_window: DEFAULT_BUSY_POLL_WINDOW,
            rss_steer: None,
        }
    }

    /// Overrides (or disables with `None`) the static IPv4 fallback.
    #[inline]
    pub const fn with_fallback_ipv4(mut self, fallback: Option<StaticFallbackIpv4>) -> Self {
        self.fallback_ipv4 = fallback;
        self
    }

    /// Configures a static global/ULA IPv6 address and optional default gateway.
    #[inline]
    pub const fn with_static_ipv6(mut self, static_ipv6: Option<StaticIpv6Config>) -> Self {
        self.static_ipv6 = static_ipv6;
        self
    }

    /// Enables or disables automatic ICMPv6 RS/RA SLAAC on Core 0.
    #[inline]
    pub const fn with_ipv6_slaac(mut self, enabled: bool) -> Self {
        self.enable_ipv6_slaac = enabled;
        self
    }

    /// Sets the poll-mode sleep cap used when MSI-X is unavailable.
    #[inline]
    pub const fn with_poll_fallback_interval(mut self, interval: Duration) -> Self {
        self.poll_fallback_interval = interval;
        self
    }

    /// Sets the adaptive NAPI busy-poll window after packet activity.
    #[inline]
    pub const fn with_busy_poll_window(mut self, window: Duration) -> Self {
        self.busy_poll_window = window;
        self
    }

    /// Enables (or disables with `None`) lock-free cross-core RSS frame
    /// steering from secondary queues to Core 0 inside [`MetalNetPool`].
    #[inline]
    pub const fn with_rss_steer(mut self, steer: Option<RssSteerConfig>) -> Self {
        self.rss_steer = steer;
        self
    }
}

/// IPv4 address transition observed during [`MetalNetStack::poll`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IpChange {
    /// DHCPv4 leased or renewed an IPv4 address (or secondary RSS core synced it).
    DhcpConfigured {
        /// Leased IPv4 CIDR.
        cidr: Ipv4Cidr,
        /// Optional default router returned by DHCPv4.
        router: Option<Ipv4Address>,
    },
    /// DHCPv4 lease expired or was deconfigured.
    DhcpDeconfigured,
    /// Static IPv4 fallback was activated after DHCPv4 timed out.
    StaticFallback {
        /// Static IPv4 CIDR.
        cidr: Ipv4Cidr,
        /// Optional default gateway.
        router: Option<Ipv4Address>,
    },
}

/// Summary of one [`MetalNetStack::poll`] pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NetPollOutcome {
    /// Monotonic uptime in milliseconds observed at poll start.
    pub uptime_ms: u64,
    /// `true` if `smoltcp` processed packets or changed socket readiness.
    pub socket_changed: bool,
    /// Optional IPv4 lease or fallback change triggered on this poll.
    pub ip_change: Option<IpChange>,
}

/// Zero-copy bare-metal UDP socket registered inside a [`MetalNetStack`]'s
/// [`SocketSet`], providing pre-allocated datagram rings for gossip, DNS,
/// low-latency RPC, and future bare-metal QUIC transports.
#[derive(Debug)]
pub struct MetalUdpSocket {
    handle: SocketHandle,
    local_port: u16,
    rx_datagrams: u64,
    tx_datagrams: u64,
}

impl MetalUdpSocket {
    /// Allocates fixed RX/TX datagram rings (`rx_slots` / `tx_slots` packets of
    /// [`DEFAULT_UDP_DATAGRAM_BYTES`] each) and binds UDP `port` on `sockets`.
    pub fn bind(
        sockets: &mut SocketSet<'_>,
        port: u16,
        rx_slots: usize,
        tx_slots: usize,
    ) -> Result<Self, UdpBindError> {
        let rx_n = rx_slots.max(1);
        let tx_n = tx_slots.max(1);
        let rx_buf = UdpPacketBuffer::new(
            vec![UdpPacketMetadata::EMPTY; rx_n],
            vec![0u8; rx_n * DEFAULT_UDP_DATAGRAM_BYTES],
        );
        let tx_buf = UdpPacketBuffer::new(
            vec![UdpPacketMetadata::EMPTY; tx_n],
            vec![0u8; tx_n * DEFAULT_UDP_DATAGRAM_BYTES],
        );
        let mut sock = udp::Socket::new(rx_buf, tx_buf);
        sock.bind(port)?;
        let handle = sockets.add(sock);
        Ok(Self {
            handle,
            local_port: port,
            rx_datagrams: 0,
            tx_datagrams: 0,
        })
    }

    /// Underlying `smoltcp` [`SocketHandle`].
    #[inline]
    pub const fn handle(&self) -> SocketHandle {
        self.handle
    }

    /// Bound local UDP port.
    #[inline]
    pub const fn local_port(&self) -> u16 {
        self.local_port
    }

    /// Total UDP datagrams received on this socket.
    #[inline]
    pub const fn rx_datagrams(&self) -> u64 {
        self.rx_datagrams
    }

    /// Total UDP datagrams queued for transmit on this socket.
    #[inline]
    pub const fn tx_datagrams(&self) -> u64 {
        self.tx_datagrams
    }

    /// Zero-copy receive: invokes `f(payload, remote_endpoint)` directly against
    /// the socket's pre-allocated RX ring buffer without copying or allocating.
    pub fn try_recv_in_place<R>(
        &mut self,
        sockets: &mut SocketSet<'_>,
        f: impl FnOnce(&[u8], IpEndpoint) -> R,
    ) -> Option<R> {
        let sock = sockets.get_mut::<udp::Socket<'_>>(self.handle);
        let (data, meta) = sock.recv().ok()?;
        self.rx_datagrams = self.rx_datagrams.saturating_add(1);
        Some(f(data, meta.endpoint))
    }

    /// Enqueues `payload` as a UDP datagram addressed to `dest`.
    pub fn try_send(
        &mut self,
        sockets: &mut SocketSet<'_>,
        dest: IpEndpoint,
        payload: &[u8],
    ) -> Result<(), UdpSendError> {
        let sock = sockets.get_mut::<udp::Socket<'_>>(self.handle);
        sock.send_slice(payload, dest)?;
        self.tx_datagrams = self.tx_datagrams.saturating_add(1);
        Ok(())
    }

    /// Zero-copy transmit: passes a mutable `len`-byte slice directly inside the
    /// UDP socket's TX ring buffer to `f`.
    pub fn try_send_in_place(
        &mut self,
        sockets: &mut SocketSet<'_>,
        dest: IpEndpoint,
        len: usize,
        f: impl FnOnce(&mut [u8]),
    ) -> Result<(), UdpSendError> {
        let sock = sockets.get_mut::<udp::Socket<'_>>(self.handle);
        let buf = sock.send(len, dest)?;
        f(buf);
        self.tx_datagrams = self.tx_datagrams.saturating_add(1);
        Ok(())
    }
}

/// Default per-destination cooldown (`500 ms`) applied by [`MetalUdpArpGuard`]
/// after an unresolved ARP lookup stalls a `smoltcp` UDP socket's TX FIFO.
pub const DEFAULT_ARP_HOL_COOLDOWN_MS: u64 = 500;

/// Guards `smoltcp`'s single-FIFO `udp::Socket` transmit ring against ARP
/// head-of-line (HOL) blocking when a peer IPv4 address is dead or unreachable.
///
/// In `smoltcp 0.12`, when a UDP packet cannot be transmitted immediately due
/// to an unresolved L2 neighbor (ARP), the packet remains stuck at the head of
/// the socket's TX queue, blocking all subsequent UDP datagrams to live peers
/// until ARP resolves. [`MetalUdpArpGuard::send_isolated`] flushes egress after
/// enqueuing, detects a stalled TX head, drains and delivers any queued inbound
/// RX datagrams via `on_spilled_rx` so nothing is dropped, resets the stalled
/// TX head via `close`/`bind`, and places the unreachable IPv4 address on a
/// short cooldown (cleared immediately when any packet arrives from that peer).
#[derive(Debug, Clone)]
pub struct MetalUdpArpGuard {
    cooldown_until_ms: BTreeMap<IpAddress, u64>,
    cooldown_ms: u64,
}

impl Default for MetalUdpArpGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl MetalUdpArpGuard {
    /// Creates a new guard with [`DEFAULT_ARP_HOL_COOLDOWN_MS`] (`500 ms`).
    #[must_use]
    pub fn new() -> Self {
        Self::with_cooldown_ms(DEFAULT_ARP_HOL_COOLDOWN_MS)
    }

    /// Creates a new guard with a custom per-IP cooldown duration in milliseconds.
    #[must_use]
    pub fn with_cooldown_ms(cooldown_ms: u64) -> Self {
        Self {
            cooldown_until_ms: BTreeMap::new(),
            cooldown_ms: cooldown_ms.max(1),
        }
    }

    /// Clears any active cooldown for IPv4 `ipv4` (call whenever an inbound packet
    /// proves that peer is reachable).
    #[inline]
    pub fn note_peer_alive(&mut self, ipv4: [u8; 4]) {
        self.note_peer_ip_alive(IpAddress::Ipv4(Ipv4Address::from_octets(ipv4)));
    }

    /// Clears any active cooldown for IPv4 or IPv6 `ip`.
    #[inline]
    pub fn note_peer_ip_alive(&mut self, ip: IpAddress) {
        self.cooldown_until_ms.remove(&ip);
    }

    /// Returns `true` if sends to IPv4 `ipv4` are currently suppressed until
    /// `now_ms` advances past the cooldown deadline.
    #[inline]
    #[must_use]
    pub fn is_cooled_down(&self, ipv4: [u8; 4], now_ms: u64) -> bool {
        self.is_ip_cooled_down(IpAddress::Ipv4(Ipv4Address::from_octets(ipv4)), now_ms)
    }

    /// Returns `true` if sends to IPv4 or IPv6 `ip` are currently suppressed.
    #[inline]
    #[must_use]
    pub fn is_ip_cooled_down(&self, ip: IpAddress, now_ms: u64) -> bool {
        self.cooldown_until_ms
            .get(&ip)
            .is_some_and(|&until| now_ms < until)
    }

    /// Marks IPv4 `ipv4` unreachable for the configured cooldown window.
    #[inline]
    pub fn mark_stalled(&mut self, ipv4: [u8; 4], now_ms: u64) {
        self.mark_ip_stalled(IpAddress::Ipv4(Ipv4Address::from_octets(ipv4)), now_ms);
    }

    /// Marks IPv4 or IPv6 `ip` unreachable for the configured cooldown window.
    #[inline]
    pub fn mark_ip_stalled(&mut self, ip: IpAddress, now_ms: u64) {
        self.cooldown_until_ms
            .insert(ip, now_ms.saturating_add(self.cooldown_ms));
    }

    /// Transmits `payload` to `dest` on `sock`, isolating the socket's TX FIFO
    /// against unresolved ARP/NDP stalls without dropping inbound RX packets.
    ///
    /// Returns `true` if the datagram left the socket's TX queue immediately,
    /// or `false` if the destination was in cooldown, stalled on ARP/NDP, or
    /// rejected by `try_send`.
    pub fn send_isolated(
        &mut self,
        stack: &mut MetalNetStack<'_>,
        sock: &mut MetalUdpSocket,
        dest: IpEndpoint,
        payload: &[u8],
        now_ms: u64,
        mut on_spilled_rx: impl FnMut(&[u8], IpEndpoint),
    ) -> bool {
        let ip = dest.addr;
        if self.is_ip_cooled_down(ip, now_ms) {
            return false;
        }
        if sock.try_send(stack.sockets_mut(), dest, payload).is_err() {
            return false;
        }
        let _ = stack.flush_egress();
        let handle = sock.handle();
        let port = sock.local_port();
        let stuck = stack
            .sockets_mut()
            .get::<udp::Socket<'_>>(handle)
            .send_queue()
            > 0;
        if stuck {
            while sock
                .try_recv_in_place(stack.sockets_mut(), |data, remote| {
                    on_spilled_rx(data, remote);
                })
                .is_some()
            {}
            let raw = stack.sockets_mut().get_mut::<udp::Socket<'_>>(handle);
            raw.close();
            let _ = raw.bind(port);
            self.mark_ip_stalled(ip, now_ms);
            false
        } else {
            self.cooldown_until_ms.remove(&ip);
            true
        }
    }
}

/// RAII guard ensuring NIC RX MSI-X interrupts are always disarmed when
/// [`MetalNetStack::wait_for_activity`] completes or is cancelled.
struct DisarmOnDrop<'a>(&'a MetalNetSmoltcp);

impl Drop for DisarmOnDrop<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.disarm_rx_irq();
    }
}

/// Zero-copy [`smoltcp::phy::Device`] wrapper that snoops incoming Ethernet
/// ARP (`0x0806`) and subnet-local IPv4 (`0x0800`) frames into [`SharedIpConfig`]
/// so secondary RSS queues learn peer MAC addresses immediately even when L2
/// ARP frames land only on Queue 0.
struct ArpSnoopDevice<'a> {
    nic: &'a mut MetalNetSmoltcp,
    shared: Option<&'a SharedIpConfig>,
    subnet: Option<Ipv4Cidr>,
    ra_out: Option<&'a Cell<Option<SlaacRouterAdvert>>>,
}

struct ArpSnoopRxToken<'a> {
    inner: crate::net_smoltcp::MetalRxToken<'a>,
    shared: Option<&'a SharedIpConfig>,
    subnet: Option<Ipv4Cidr>,
    ra_out: Option<&'a Cell<Option<SlaacRouterAdvert>>>,
}

#[inline]
const fn is_unicast_ipv4(ip: Ipv4Address) -> bool {
    !ip.is_unspecified() && !ip.is_broadcast() && !ip.is_multicast()
}

#[inline]
fn snoop_ethernet_frame(
    frame: &[u8],
    shared: Option<&SharedIpConfig>,
    subnet: Option<Ipv4Cidr>,
    ra_out: Option<&Cell<Option<SlaacRouterAdvert>>>,
) {
    if frame.len() < 34 {
        return;
    }
    let etype = u16::from_be_bytes([frame[12], frame[13]]);
    if etype == 0x86DD {
        if let Some(cell) = ra_out
            && let Some(ra) = parse_icmpv6_router_advert(frame)
        {
            cell.set(Some(ra));
        }
        return;
    }
    let Some(shared) = shared else {
        return;
    };
    if etype == 0x0806 && frame.len() >= 42 {
        // Ethernet/IPv4 ARP (`htype=1, ptype=0x0800, hlen=6, plen=4`).
        if frame[14..20] == [0x00, 0x01, 0x08, 0x00, 0x06, 0x04] {
            let sha = [
                frame[22], frame[23], frame[24], frame[25], frame[26], frame[27],
            ];
            let spa = Ipv4Address::from_octets([frame[28], frame[29], frame[30], frame[31]]);
            if is_unicast_ipv4(spa) {
                shared.publish_arp(spa, sha);
            }
        }
    } else if etype == 0x0800
        && let Some(cidr) = subnet
    {
        let src_ip = Ipv4Address::from_octets([frame[26], frame[27], frame[28], frame[29]]);
        if is_unicast_ipv4(src_ip) && cidr.contains_addr(&src_ip) {
            let src_mac = [frame[6], frame[7], frame[8], frame[9], frame[10], frame[11]];
            shared.publish_arp(src_ip, src_mac);
        }
    }
}

impl phy::RxToken for ArpSnoopRxToken<'_> {
    fn consume<R, F>(self, f: F) -> R
    where
        F: FnOnce(&[u8]) -> R,
    {
        let shared = self.shared;
        let subnet = self.subnet;
        let ra_out = self.ra_out;
        self.inner.consume(|frame| {
            snoop_ethernet_frame(frame, shared, subnet, ra_out);
            f(frame)
        })
    }
}

impl Device for ArpSnoopDevice<'_> {
    type RxToken<'a>
        = ArpSnoopRxToken<'a>
    where
        Self: 'a;
    type TxToken<'a>
        = crate::net_smoltcp::MetalTxToken<'a>
    where
        Self: 'a;

    fn receive(
        &mut self,
        timestamp: SmolInstant,
    ) -> Option<(Self::RxToken<'_>, Self::TxToken<'_>)> {
        let (rx, tx) = self.nic.receive(timestamp)?;
        Some((
            ArpSnoopRxToken {
                inner: rx,
                shared: self.shared,
                subnet: self.subnet,
                ra_out: self.ra_out,
            },
            tx,
        ))
    }

    fn transmit(&mut self, timestamp: SmolInstant) -> Option<Self::TxToken<'_>> {
        self.nic.transmit(timestamp)
    }

    fn capabilities(&self) -> DeviceCapabilities {
        self.nic.capabilities()
    }
}

/// One-shot zero-alloc [`smoltcp::phy::Device`] delivering a single synthetic
/// 42-byte Ethernet ARP Reply frame so `smoltcp` populates its private
/// neighbor cache on secondary RSS stacks without touching the physical NIC.
struct SyntheticArpDevice {
    frame: Option<[u8; 42]>,
}

struct SyntheticArpRx([u8; 42]);
struct SyntheticArpTx;

impl phy::RxToken for SyntheticArpRx {
    fn consume<R, F>(self, f: F) -> R
    where
        F: FnOnce(&[u8]) -> R,
    {
        f(&self.0)
    }
}

impl phy::TxToken for SyntheticArpTx {
    fn consume<R, F>(self, len: usize, f: F) -> R
    where
        F: FnOnce(&mut [u8]) -> R,
    {
        let mut discard = [0u8; 64];
        f(&mut discard[..len.min(64)])
    }
}

impl Device for SyntheticArpDevice {
    type RxToken<'a>
        = SyntheticArpRx
    where
        Self: 'a;
    type TxToken<'a>
        = SyntheticArpTx
    where
        Self: 'a;

    fn receive(&mut self, _ts: SmolInstant) -> Option<(Self::RxToken<'_>, Self::TxToken<'_>)> {
        self.frame
            .take()
            .map(|buf| (SyntheticArpRx(buf), SyntheticArpTx))
    }

    fn transmit(&mut self, _ts: SmolInstant) -> Option<Self::TxToken<'_>> {
        None
    }

    fn capabilities(&self) -> DeviceCapabilities {
        let mut caps = DeviceCapabilities::default();
        caps.medium = Medium::Ethernet;
        caps.max_transmission_unit = 1514;
        caps
    }
}

fn build_synthetic_arp_reply(
    our_mac: [u8; 6],
    our_ip: Ipv4Address,
    peer_mac: [u8; 6],
    peer_ip: Ipv4Address,
) -> [u8; 42] {
    let mut f = [0u8; 42];
    f[0..6].copy_from_slice(&our_mac);
    f[6..12].copy_from_slice(&peer_mac);
    f[12] = 0x08;
    f[13] = 0x06; // ARP
    f[14..20].copy_from_slice(&[0x00, 0x01, 0x08, 0x00, 0x06, 0x04]);
    f[20] = 0x00;
    f[21] = 0x02; // ARP Reply
    f[22..28].copy_from_slice(&peer_mac);
    f[28..32].copy_from_slice(&peer_ip.octets());
    f[32..38].copy_from_slice(&our_mac);
    f[38..42].copy_from_slice(&our_ip.octets());
    f
}

/// Per-queue [`smoltcp::phy::Device`] wrapper that snoops ARP AND intercepts
/// frames owned by another RSS core (`target_core != local_core`) before the
/// local `smoltcp` interface can emit spurious TCP RST or ICMP Port Unreachable
/// replies.
struct RssSteerDevice<'a> {
    nic: &'a mut MetalNetSmoltcp,
    local_core: usize,
    shared: &'a SharedIpConfig,
    subnet: Option<Ipv4Cidr>,
    steer: &'a SharedRssSteer,
    steer_txs: &'a [MetalSender<Vec<u8>>],
    steered_in_pass: &'a mut usize,
    ra_out: Option<&'a Cell<Option<SlaacRouterAdvert>>>,
}

impl Device for RssSteerDevice<'_> {
    type RxToken<'a>
        = ArpSnoopRxToken<'a>
    where
        Self: 'a;
    type TxToken<'a>
        = crate::net_smoltcp::MetalTxToken<'a>
    where
        Self: 'a;

    fn receive(
        &mut self,
        timestamp: SmolInstant,
    ) -> Option<(Self::RxToken<'_>, Self::TxToken<'_>)> {
        let (rx, tx) = self.nic.receive(timestamp)?;
        let frame = rx.as_slice();
        if let Some(target_core) = self.steer.target_core(frame)
            && target_core != self.local_core
            && let Some(target_tx) = self.steer_txs.get(target_core)
        {
            snoop_ethernet_frame(frame, Some(self.shared), self.subnet, None);
            match target_tx.try_send(frame.to_vec()) {
                Ok(()) => self.steer.record_steered(),
                Err(_) => self.steer.record_drop(),
            }
            *self.steered_in_pass = self.steered_in_pass.saturating_add(1);
            // Dropping `(rx, tx)` reposts the NIC RX descriptor immediately.
            return None;
        }
        Some((
            ArpSnoopRxToken {
                inner: rx,
                shared: Some(self.shared),
                subnet: self.subnet,
                ra_out: self.ra_out,
            },
            tx,
        ))
    }

    fn transmit(&mut self, timestamp: SmolInstant) -> Option<Self::TxToken<'_>> {
        self.nic.transmit(timestamp)
    }

    fn capabilities(&self) -> DeviceCapabilities {
        self.nic.capabilities()
    }
}

/// Primary-queue [`smoltcp::phy::Device`] injecting a single steered Ethernet
/// frame received from a secondary RSS queue into Core 0's `smoltcp` interface
/// while using Core 0's real NIC TX ring for any immediate protocol response.
struct SteeredIngressDevice<'a> {
    nic: &'a mut MetalNetSmoltcp,
    frame: Option<Vec<u8>>,
    shared: Option<&'a SharedIpConfig>,
    subnet: Option<Ipv4Cidr>,
    ra_out: Option<&'a Cell<Option<SlaacRouterAdvert>>>,
}

struct SteeredRxToken<'a> {
    frame: Vec<u8>,
    shared: Option<&'a SharedIpConfig>,
    subnet: Option<Ipv4Cidr>,
    ra_out: Option<&'a Cell<Option<SlaacRouterAdvert>>>,
}

impl phy::RxToken for SteeredRxToken<'_> {
    fn consume<R, F>(self, f: F) -> R
    where
        F: FnOnce(&[u8]) -> R,
    {
        snoop_ethernet_frame(&self.frame, self.shared, self.subnet, self.ra_out);
        f(&self.frame)
    }
}

impl Device for SteeredIngressDevice<'_> {
    type RxToken<'a>
        = SteeredRxToken<'a>
    where
        Self: 'a;
    type TxToken<'a>
        = crate::net_smoltcp::MetalTxToken<'a>
    where
        Self: 'a;

    fn receive(
        &mut self,
        timestamp: SmolInstant,
    ) -> Option<(Self::RxToken<'_>, Self::TxToken<'_>)> {
        self.frame.as_ref()?;
        let tx = self.nic.transmit(timestamp)?;
        let frame = self.frame.take()?;
        Some((
            SteeredRxToken {
                frame,
                shared: self.shared,
                subnet: self.subnet,
                ra_out: self.ra_out,
            },
            tx,
        ))
    }

    fn transmit(&mut self, timestamp: SmolInstant) -> Option<Self::TxToken<'_>> {
        self.nic.transmit(timestamp)
    }

    fn capabilities(&self) -> DeviceCapabilities {
        self.nic.capabilities()
    }
}

/// Race-free combined waiter parking Core 0 until EITHER its own NIC MSI-X
/// interrupt fires OR a secondary RSS core steers a frame into `steer_rx`.
///
/// Any received steered frame is stored immediately into `steered_staged` so
/// cancellation (for example by `timeout`) can never drop a popped frame.
struct WaitNetOrSteer<'a, F: FnMut() -> bool + Unpin> {
    irq_wait: DeviceIrqWait<F>,
    steer_recv: Option<MetalRecvFuture<'a, Vec<u8>>>,
    steered_staged: &'a mut Option<Vec<u8>>,
}

impl<F: FnMut() -> bool + Unpin> Future for WaitNetOrSteer<'_, F> {
    type Output = ();

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        if this.steered_staged.is_some() {
            return Poll::Ready(());
        }
        if let Some(recv) = this.steer_recv.as_mut() {
            match Pin::new(recv).poll(cx) {
                Poll::Ready(Some(frame)) => {
                    *this.steered_staged = Some(frame);
                    return Poll::Ready(());
                }
                Poll::Ready(None) => {
                    // All secondary senders closed (shutdown); stop polling closed channel.
                    this.steer_recv = None;
                }
                Poll::Pending => {}
            }
        }
        match Pin::new(&mut this.irq_wait).poll(cx) {
            Poll::Ready(_) => Poll::Ready(()),
            Poll::Pending => Poll::Pending,
        }
    }
}

/// Bare-metal async IPv4/DHCPv4 + MSI-X network stack over [`MetalNetSmoltcp`]
/// with SPDK-style batched RX/TX doorbell coalescing.
pub struct MetalNetStack<'a> {
    nic: MetalNetSmoltcp,
    iface: Interface,
    sockets: SocketSet<'a>,
    dhcp_handle: Option<SocketHandle>,
    shared_ip: Option<Arc<SharedIpConfig>>,
    local_core: usize,
    ephemeral_port_range: (u16, u16),
    shared_steer: Option<Arc<SharedRssSteer>>,
    steer_rx: Option<MetalReceiver<Vec<u8>>>,
    steered_staged: Option<Vec<u8>>,
    steer_txs: Option<Arc<[MetalSender<Vec<u8>>]>>,
    observed_ip_version: u64,
    observed_ipv6_version: u64,
    observed_arp_version: u64,
    irq_slot: u8,
    fallback_ipv4: Option<StaticFallbackIpv4>,
    static_ipv6: Option<StaticIpv6Config>,
    enable_ipv6_slaac: bool,
    rs_sent_count: u8,
    last_rs_ms: u64,
    pending_slaac_ra: Cell<Option<SlaacRouterAdvert>>,
    poll_fallback_interval: Duration,
    busy_poll_window_ns: u64,
    last_activity_ns: u64,
    leased_ip: Option<Ipv4Cidr>,
    link_local_ipv6: Ipv6Address,
    leased_ipv6: Option<Ipv6Cidr>,
    ipv6_gateway: Option<Ipv6Address>,
    dns_server: Option<Ipv4Address>,
    using_fallback: bool,
}

impl fmt::Debug for MetalNetStack<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalNetStack")
            .field("driver", &self.nic.driver_name())
            .field("queue_index", &self.nic.queue_index())
            .field("msix_enabled", &self.nic.msix_enabled())
            .field("irq_slot", &self.irq_slot)
            .field("leased_ip", &self.leased_ip)
            .field("link_local_ipv6", &self.link_local_ipv6)
            .field("leased_ipv6", &self.leased_ipv6)
            .field("using_fallback", &self.using_fallback)
            .finish_non_exhaustive()
    }
}

impl<'a> MetalNetStack<'a> {
    /// Wraps `nic` in a primary `smoltcp` Ethernet/IPv4+IPv6 interface with an active
    /// DHCPv4 client socket, automatic EUI-64 link-local IPv6, optional SLAAC/static
    /// IPv6, and MSI-X reactor wake integration.
    pub fn new(nic: impl Into<MetalNetSmoltcp>, config: NetStackConfig) -> Self {
        Self::new_primary_with_shared_ip(nic, config, None)
    }

    /// Wraps `nic` in a primary `smoltcp` Ethernet/IPv4+IPv6 interface that publishes
    /// its DHCPv4/fallback/IPv6 lease into `shared_ip` for secondary RSS worker cores.
    pub fn new_primary_with_shared_ip(
        nic: impl Into<MetalNetSmoltcp>,
        config: NetStackConfig,
        shared_ip: Option<Arc<SharedIpConfig>>,
    ) -> Self {
        let mut nic = nic.into();
        let mac = nic.mac_address();
        let link_local_ipv6 = eui64_link_local(mac);
        let mut iface_cfg = IfaceConfig::new(EthernetAddress(mac).into());
        iface_cfg.random_seed = config.random_seed;
        let mut iface = Interface::new(iface_cfg, &mut nic, SmolInstant::from_micros(0));
        iface.update_ip_addrs(|addrs| {
            let _ = addrs.push(IpCidr::Ipv6(Ipv6Cidr::new(link_local_ipv6, 64)));
        });
        let mut sockets = SocketSet::new(vec![]);
        let dhcp_handle = Some(sockets.add(dhcpv4::Socket::new()));
        let default_eph = config
            .rss_steer
            .and_then(|r| r.client_ephemeral_range)
            .unwrap_or(DEFAULT_EPHEMERAL_PORT_RANGE);
        let mut stack = Self {
            nic,
            iface,
            sockets,
            dhcp_handle,
            shared_ip,
            local_core: 0,
            ephemeral_port_range: default_eph,
            shared_steer: None,
            steer_rx: None,
            steered_staged: None,
            steer_txs: None,
            observed_ip_version: 0,
            observed_ipv6_version: 0,
            observed_arp_version: 0,
            irq_slot: config.irq_slot,
            fallback_ipv4: config.fallback_ipv4,
            static_ipv6: config.static_ipv6,
            enable_ipv6_slaac: config.enable_ipv6_slaac,
            rs_sent_count: 0,
            last_rs_ms: 0,
            pending_slaac_ra: Cell::new(None),
            poll_fallback_interval: config.poll_fallback_interval,
            busy_poll_window_ns: u64::try_from(config.busy_poll_window.as_nanos())
                .unwrap_or(u64::MAX),
            last_activity_ns: 0,
            leased_ip: None,
            link_local_ipv6,
            leased_ipv6: None,
            ipv6_gateway: None,
            dns_server: None,
            using_fallback: false,
        };
        if let Some(v6) = config.static_ipv6 {
            stack.apply_ipv6(v6.cidr, v6.gateway);
            if let Some(ref shared) = stack.shared_ip {
                shared.publish_ipv6(v6.cidr, v6.gateway);
            }
        }
        stack
    }

    fn attach_steer_mesh(
        &mut self,
        local_core: usize,
        shared_steer: Arc<SharedRssSteer>,
        steer_rx: MetalReceiver<Vec<u8>>,
        steer_txs: Arc<[MetalSender<Vec<u8>>]>,
    ) {
        self.local_core = local_core;
        self.ephemeral_port_range = shared_steer.ephemeral_range_for_core(local_core);
        self.shared_steer = Some(shared_steer);
        self.steer_rx = Some(steer_rx);
        self.steer_txs = Some(steer_txs);
    }

    /// Wraps a secondary per-core RSS queue (`queue_index >= 1`) in a lock-free
    /// `smoltcp` stack that syncs its IPv4 address and gateway atomically from
    /// Core 0's `shared_ip` without spawning a duplicate DHCPv4 client.
    pub fn new_secondary(
        nic: impl Into<MetalNetSmoltcp>,
        irq_slot: u8,
        random_seed: u64,
        poll_fallback_interval: Duration,
        shared_ip: Arc<SharedIpConfig>,
    ) -> Self {
        let mut nic = nic.into();
        let mac = nic.mac_address();
        let link_local_ipv6 = eui64_link_local(mac);
        let mut iface_cfg = IfaceConfig::new(EthernetAddress(mac).into());
        iface_cfg.random_seed = random_seed;
        let mut iface = Interface::new(iface_cfg, &mut nic, SmolInstant::from_micros(0));
        iface.update_ip_addrs(|addrs| {
            let _ = addrs.push(IpCidr::Ipv6(Ipv6Cidr::new(link_local_ipv6, 64)));
        });
        let sockets = SocketSet::new(vec![]);
        let mut stack = Self {
            nic,
            iface,
            sockets,
            dhcp_handle: None,
            shared_ip: Some(shared_ip),
            local_core: 0,
            ephemeral_port_range: DEFAULT_EPHEMERAL_PORT_RANGE,
            shared_steer: None,
            steer_rx: None,
            steered_staged: None,
            steer_txs: None,
            observed_ip_version: 0,
            observed_ipv6_version: 0,
            observed_arp_version: 0,
            irq_slot,
            fallback_ipv4: None,
            static_ipv6: None,
            enable_ipv6_slaac: false,
            rs_sent_count: 0,
            last_rs_ms: 0,
            pending_slaac_ra: Cell::new(None),
            poll_fallback_interval,
            busy_poll_window_ns: u64::try_from(DEFAULT_BUSY_POLL_WINDOW.as_nanos())
                .unwrap_or(u64::MAX),
            last_activity_ns: 0,
            leased_ip: None,
            link_local_ipv6,
            leased_ipv6: None,
            ipv6_gateway: None,
            dns_server: None,
            using_fallback: false,
        };
        let _ = stack.sync_secondary_ip();
        stack
    }

    /// Underlying [`MetalNetSmoltcp`] driver.
    #[inline]
    pub const fn nic(&self) -> &MetalNetSmoltcp {
        &self.nic
    }

    /// 0-based hardware NIC RX/TX queue pair index owned by this stack.
    #[inline]
    pub const fn queue_index(&self) -> u16 {
        self.nic.queue_index()
    }

    /// Shared access to the `smoltcp` [`SocketSet`].
    #[inline]
    pub const fn sockets(&self) -> &SocketSet<'a> {
        &self.sockets
    }

    /// Mutable access to the `smoltcp` [`SocketSet`] for registering and
    /// driving TCP/UDP sockets.
    #[inline]
    pub fn sockets_mut(&mut self) -> &mut SocketSet<'a> {
        &mut self.sockets
    }

    /// Mutable access to the underlying `smoltcp` [`Interface`].
    #[inline]
    pub fn interface_mut(&mut self) -> &mut Interface {
        &mut self.iface
    }

    /// Splits simultaneous mutable borrows of the `smoltcp` [`smoltcp::iface::Context`]
    /// and [`SocketSet`] for opening outbound TCP client connections (`tcp::Socket::connect`).
    #[inline]
    pub fn context_and_sockets_mut(
        &mut self,
    ) -> (&mut smoltcp::iface::Context, &mut SocketSet<'a>) {
        (self.iface.context(), &mut self.sockets)
    }

    /// Inclusive outbound ephemeral TCP/UDP client port range owned by this
    /// stack's core (`49_152..=65_535` on single-queue hardware, or this core's
    /// disjoint RSS partition under multi-queue [`MetalNetPool`]).
    #[inline]
    pub const fn ephemeral_port_range(&self) -> (u16, u16) {
        self.ephemeral_port_range
    }

    /// Primary IPv4 DNS resolver learned via DHCPv4 (or synced from Core 0), if any.
    #[inline]
    pub const fn dns_server(&self) -> Option<Ipv4Address> {
        self.dns_server
    }

    /// Human-readable NIC driver label (`"aws-ena"` or `"virtio-net"`).
    #[inline]
    pub const fn driver_name(&self) -> &'static str {
        self.nic.driver_name()
    }

    /// 6-byte Ethernet MAC address of the NIC.
    #[inline]
    pub const fn mac_address(&self) -> [u8; 6] {
        self.nic.mac_address()
    }

    /// Returns `true` if PCIe MSI-X RX interrupts are enabled on the NIC.
    #[inline]
    pub const fn msix_enabled(&self) -> bool {
        self.nic.msix_enabled()
    }

    /// Returns `true` if hardware/hypervisor TX L4 checksum offload is active.
    #[inline]
    pub const fn tx_csum_offload(&self) -> bool {
        self.nic.tx_csum_offload()
    }

    /// Device IRQ slot wired to this NIC's MSI-X RX route.
    #[inline]
    pub const fn irq_slot(&self) -> u8 {
        self.irq_slot
    }

    /// Total MSI-X device interrupts recorded on [`Self::irq_slot`].
    #[inline]
    pub fn irq_count(&self) -> u64 {
        device_irq_count(self.irq_slot)
    }

    /// Total TX frames dropped due to DMA ring exhaustion.
    #[inline]
    pub const fn tx_drops(&self) -> u64 {
        self.nic.tx_drops()
    }

    /// Total Ethernet frames received on this queue.
    #[inline]
    pub const fn rx_packets(&self) -> u64 {
        self.nic.rx_packets()
    }

    /// Total Ethernet frames transmitted on this queue.
    #[inline]
    pub const fn tx_packets(&self) -> u64 {
        self.nic.tx_packets()
    }

    /// Total RX + TX PCIe MMIO doorbell writes issued on this queue (coalesced
    /// per poll/flush burst).
    #[inline]
    pub const fn doorbell_rings(&self) -> u64 {
        self.nic.doorbell_rings()
    }

    /// Returns `true` if the NIC RX ring or primary RSS steer inbox currently
    /// has at least one pending packet.
    #[inline]
    pub fn has_rx_pending(&self) -> bool {
        self.nic.has_rx_pending()
            || self.steered_staged.is_some()
            || self.steer_rx.as_ref().is_some_and(|rx| !rx.is_empty())
    }

    /// Total frames steered from secondary RSS queues to Core 0 (0 if steering disabled).
    #[inline]
    pub fn steered_rx_frames(&self) -> u64 {
        self.shared_steer
            .as_ref()
            .map_or(0, |s| s.steered_frames())
    }

    /// Total steered frames dropped due to bounded cross-core channel saturation.
    #[inline]
    pub fn steered_rx_drops(&self) -> u64 {
        self.shared_steer
            .as_ref()
            .map_or(0, |s| s.steered_drops())
    }

    /// Returns the shared atomic RSS steering filter, if steering is active.
    #[inline]
    pub fn shared_rss_steer(&self) -> Option<&Arc<SharedRssSteer>> {
        self.shared_steer.as_ref()
    }

    /// Currently active IPv4 address (either DHCPv4 lease or static fallback).
    #[inline]
    pub const fn leased_ip(&self) -> Option<Ipv4Cidr> {
        self.leased_ip
    }

    /// Interface's RFC 4291 modified EUI-64 IPv6 link-local address (`fe80::/64`).
    #[inline]
    pub const fn link_local_ipv6(&self) -> Ipv6Address {
        self.link_local_ipv6
    }

    /// Currently active global/ULA IPv6 address (either SLAAC or static config).
    #[inline]
    pub const fn leased_ipv6(&self) -> Option<Ipv6Cidr> {
        self.leased_ipv6
    }

    /// Currently active default IPv6 gateway (learned via Router Advertisement or static config).
    #[inline]
    pub const fn ipv6_gateway(&self) -> Option<Ipv6Address> {
        self.ipv6_gateway
    }

    /// Returns `true` if the active IPv4 address came from the static fallback.
    #[inline]
    pub const fn is_fallback_ip(&self) -> bool {
        self.using_fallback
    }

    /// Configures a global/ULA IPv6 CIDR and optional default IPv6 gateway
    /// without disturbing the active IPv4 lease or EUI-64 link-local address.
    pub fn configure_ipv6(&mut self, cidr: Ipv6Cidr, router: Option<Ipv6Address>) {
        self.apply_ipv6(cidr, router);
        if let Some(ref shared) = self.shared_ip {
            shared.publish_ipv6(cidr, router);
        }
    }

    /// Transmits an RFC 4861 ICMPv6 Router Solicitation (`ff02::2`) directly on
    /// this interface to trigger immediate SLAAC Router Advertisements.
    pub fn send_router_solicitation(&mut self) -> bool {
        let frame = build_icmpv6_router_solicit(self.nic.mac_address());
        let ts = SmolInstant::from_micros((now().as_nanos() / 1_000) as i64);
        if let Some(tx) = self.nic.transmit(ts) {
            use smoltcp::phy::TxToken as _;
            tx.consume(frame.len(), |buf| {
                buf.copy_from_slice(&frame);
            });
            true
        } else {
            false
        }
    }

    fn apply_ipv4(&mut self, cidr: Ipv4Cidr, router: Option<Ipv4Address>) {
        self.iface.update_ip_addrs(|addrs| {
            // Preserve IPv6 link-local and SLAAC/static CIDRs across DHCPv4 renewals.
            addrs.retain(|c| !matches!(c, IpCidr::Ipv4(_)));
            let _ = addrs.push(IpCidr::Ipv4(cidr));
        });
        if let Some(gw) = router {
            let _ = self.iface.routes_mut().add_default_ipv4_route(gw);
        } else {
            self.iface.routes_mut().remove_default_ipv4_route();
        }
        self.leased_ip = Some(cidr);
        // Re-sync shared ARP entries once the IPv4 address is active on this interface.
        self.observed_arp_version = 0;
    }

    fn apply_ipv6(&mut self, cidr: Ipv6Cidr, router: Option<Ipv6Address>) {
        let link_local = self.link_local_ipv6;
        self.iface.update_ip_addrs(|addrs| {
            // Preserve IPv4 CIDR and EUI-64 link-local `fe80::/64`; replace any prior global IPv6.
            addrs.retain(|c| match c {
                IpCidr::Ipv4(_) => true,
                IpCidr::Ipv6(v6) => v6.address() == link_local,
            });
            if cidr.address() != link_local {
                let _ = addrs.push(IpCidr::Ipv6(cidr));
            }
        });
        if let Some(gw) = router {
            let _ = self.iface.routes_mut().add_default_ipv6_route(gw);
        } else {
            self.iface.routes_mut().remove_default_ipv6_route();
        }
        self.leased_ipv6 = Some(cidr);
        self.ipv6_gateway = router;
    }

    fn clear_ipv6(&mut self) {
        let link_local = self.link_local_ipv6;
        self.iface.update_ip_addrs(|addrs| {
            addrs.retain(|c| match c {
                IpCidr::Ipv4(_) => true,
                IpCidr::Ipv6(v6) => v6.address() == link_local,
            });
        });
        self.iface.routes_mut().remove_default_ipv6_route();
        self.leased_ipv6 = None;
        self.ipv6_gateway = None;
    }

    fn sync_shared_arp(&mut self, ts: SmolInstant) {
        let Some(ref shared) = self.shared_ip else {
            return;
        };
        let Some(cidr) = self.leased_ip else {
            return;
        };
        if shared.arp_version() == self.observed_arp_version {
            return;
        }
        let (ver, entries, count) = shared.arp_snapshot();
        self.observed_arp_version = ver;
        let our_mac = self.nic.mac_address();
        let our_ip = cidr.address();
        for &(peer_ip, peer_mac) in &entries[..count] {
            if !cidr.contains_addr(&peer_ip) {
                continue;
            }
            let frame = build_synthetic_arp_reply(our_mac, our_ip, peer_mac, peer_ip);
            let mut dev = SyntheticArpDevice { frame: Some(frame) };
            let _ = self
                .iface
                .poll_ingress_single(ts, &mut dev, &mut self.sockets);
        }
    }

    fn clear_ipv4(&mut self) {
        self.iface
            .update_ip_addrs(|addrs| addrs.retain(|c| !matches!(c, IpCidr::Ipv4(_))));
        self.iface.routes_mut().remove_default_ipv4_route();
        self.leased_ip = None;
        self.dns_server = None;
    }

    fn sync_secondary_ip(&mut self) -> Option<IpChange> {
        let (v6_update, v4_update, dns) = {
            let shared = self.shared_ip.as_ref()?;
            let v6_update = if shared.ipv6_version() != self.observed_ipv6_version {
                Some(shared.ipv6_snapshot())
            } else {
                None
            };
            let ver = shared.version();
            let v4_update = if ver != self.observed_ip_version {
                Some(shared.snapshot())
            } else {
                None
            };
            (v6_update, v4_update, shared.dns_server())
        };
        if let Some((v6_ver, maybe_v6)) = v6_update {
            self.observed_ipv6_version = v6_ver;
            match maybe_v6 {
                Some((cidr, router)) => self.apply_ipv6(cidr, router),
                None => self.clear_ipv6(),
            }
        }
        let Some((snap_ver, maybe_ip)) = v4_update else {
            self.dns_server = dns;
            return None;
        };
        self.observed_ip_version = snap_ver;
        match maybe_ip {
            Some((cidr, router)) => {
                self.apply_ipv4(cidr, router);
                self.dns_server = dns;
                self.using_fallback = false;
                Some(IpChange::DhcpConfigured { cidr, router })
            }
            None => {
                self.clear_ipv4();
                self.using_fallback = false;
                Some(IpChange::DhcpDeconfigured)
            }
        }
    }

    fn advance_ip_config(&mut self, uptime_ms: u64) -> Option<IpChange> {
        let mut ip_change = if self.dhcp_handle.is_none() {
            self.sync_secondary_ip()
        } else {
            None
        };

        if let Some(dhcp_h) = self.dhcp_handle {
            enum DhcpAction {
                Configured(Ipv4Cidr, Option<Ipv4Address>, Option<Ipv4Address>),
                Deconfigured,
            }
            let dhcp_action = self
                .sockets
                .get_mut::<dhcpv4::Socket<'_>>(dhcp_h)
                .poll()
                .map(|event| match event {
                    DhcpEvent::Configured(cfg) => DhcpAction::Configured(
                        cfg.address,
                        cfg.router,
                        cfg.dns_servers.first().copied(),
                    ),
                    DhcpEvent::Deconfigured => DhcpAction::Deconfigured,
                });
            if let Some(action) = dhcp_action {
                match action {
                    DhcpAction::Configured(cidr, router, dns) => {
                        self.apply_ipv4(cidr, router);
                        self.dns_server = dns;
                        self.using_fallback = false;
                        if let Some(ref shared) = self.shared_ip {
                            shared.publish_dns(dns);
                            shared.publish(cidr, router);
                        }
                        ip_change = Some(IpChange::DhcpConfigured { cidr, router });
                    }
                    DhcpAction::Deconfigured => {
                        self.clear_ipv4();
                        self.using_fallback = false;
                        if let Some(ref shared) = self.shared_ip {
                            shared.clear();
                        }
                        ip_change = Some(IpChange::DhcpDeconfigured);
                    }
                }
            }

            if self.leased_ip.is_none()
                && let Some(fb) = self.fallback_ipv4
                && Duration::from_millis(uptime_ms) >= fb.after
            {
                let fallback_dns = if fb.gateway == Some(Ipv4Address::new(10, 0, 2, 2)) {
                    Some(Ipv4Address::new(10, 0, 2, 3))
                } else {
                    fb.gateway
                };
                self.apply_ipv4(fb.cidr, fb.gateway);
                self.dns_server = fallback_dns;
                self.using_fallback = true;
                if let Some(ref shared) = self.shared_ip {
                    shared.publish_dns(fallback_dns);
                    shared.publish(fb.cidr, fb.gateway);
                }
                ip_change = Some(IpChange::StaticFallback {
                    cidr: fb.cidr,
                    router: fb.gateway,
                });
            }

            // Advance IPv6 SLAAC on Core 0 when enabled and no static IPv6 was configured.
            if self.enable_ipv6_slaac && self.static_ipv6.is_none() {
                if let Some(ra) = self.pending_slaac_ra.take() {
                    let gw = (ra.router_lifetime_secs > 0).then_some(ra.router);
                    if let Some(prefix_cidr) = ra.prefix {
                        let slaac_ip =
                            eui64_slaac_address(prefix_cidr.address(), self.nic.mac_address());
                        let new_cidr = Ipv6Cidr::new(slaac_ip, prefix_cidr.prefix_len());
                        if self.leased_ipv6 != Some(new_cidr) || self.ipv6_gateway != gw {
                            self.configure_ipv6(new_cidr, gw);
                        }
                    } else if let Some(existing_cidr) = self.leased_ipv6
                        && self.ipv6_gateway != gw
                    {
                        self.configure_ipv6(existing_cidr, gw);
                    }
                } else if self.leased_ipv6.is_none()
                    && self.rs_sent_count < 3
                    && (self.rs_sent_count == 0
                        || uptime_ms.saturating_sub(self.last_rs_ms) >= 1_000)
                    && self.send_router_solicitation()
                {
                    self.rs_sent_count += 1;
                    self.last_rs_ms = uptime_ms;
                }
            }
        }

        ip_change
    }

    fn drain_steered_ingress(&mut self, ts: SmolInstant) -> (usize, bool) {
        if self.steer_rx.is_none() && self.steered_staged.is_none() {
            return (0, false);
        }
        let mut processed = 0usize;
        let mut socket_changed = false;
        let subnet = self.leased_ip;
        for _ in 0..MAX_INGRESS_BURST {
            let next_frame = if let Some(staged) = self.steered_staged.take() {
                Some(staged)
            } else if let Some(ref mut rx) = self.steer_rx {
                rx.try_recv().ok()
            } else {
                None
            };
            let Some(frame) = next_frame else {
                break;
            };
            let ra_out = (self.dhcp_handle.is_some() && self.enable_ipv6_slaac)
                .then_some(&self.pending_slaac_ra);
            let mut dev = SteeredIngressDevice {
                nic: &mut self.nic,
                frame: Some(frame),
                shared: self.shared_ip.as_deref(),
                subnet,
                ra_out,
            };
            let res = self
                .iface
                .poll_ingress_single(ts, &mut dev, &mut self.sockets);
            if let Some(undelivered) = dev.frame.take() {
                // TX ring temporarily full; stage back for next pass without dropping.
                self.steered_staged = Some(undelivered);
                break;
            }
            processed += 1;
            if matches!(res, PollIngressSingleResult::SocketStateChanged) {
                socket_changed = true;
            }
        }
        (processed, socket_changed)
    }

    fn drain_nic_ingress_inner(&mut self, ts: SmolInstant) -> bool {
        let subnet = self.leased_ip;
        let ra_out = (self.dhcp_handle.is_some() && self.enable_ipv6_slaac)
            .then_some(&self.pending_slaac_ra);
        let mut socket_changed = false;
        if let (Some(shared), Some(steer), Some(steer_txs)) = (
            self.shared_ip.as_deref(),
            self.shared_steer.as_deref(),
            self.steer_txs.as_deref(),
        ) {
            let local_core = self.local_core;
            for _ in 0..MAX_INGRESS_BURST {
                let mut steered_in_pass = 0usize;
                let mut dev = RssSteerDevice {
                    nic: &mut self.nic,
                    local_core,
                    shared,
                    subnet,
                    steer,
                    steer_txs,
                    steered_in_pass: &mut steered_in_pass,
                    ra_out,
                };
                match self
                    .iface
                    .poll_ingress_single(ts, &mut dev, &mut self.sockets)
                {
                    PollIngressSingleResult::None => {
                        if steered_in_pass == 0 {
                            break;
                        }
                    }
                    PollIngressSingleResult::PacketProcessed => {}
                    PollIngressSingleResult::SocketStateChanged => socket_changed = true,
                }
            }
        } else if self.shared_ip.is_some() || ra_out.is_some() {
            let mut snoop = ArpSnoopDevice {
                nic: &mut self.nic,
                shared: self.shared_ip.as_deref(),
                subnet,
                ra_out,
            };
            for _ in 0..MAX_INGRESS_BURST {
                match self
                    .iface
                    .poll_ingress_single(ts, &mut snoop, &mut self.sockets)
                {
                    PollIngressSingleResult::None => break,
                    PollIngressSingleResult::PacketProcessed => {}
                    PollIngressSingleResult::SocketStateChanged => socket_changed = true,
                }
            }
        } else {
            for _ in 0..MAX_INGRESS_BURST {
                match self
                    .iface
                    .poll_ingress_single(ts, &mut self.nic, &mut self.sockets)
                {
                    PollIngressSingleResult::None => break,
                    PollIngressSingleResult::PacketProcessed => {}
                    PollIngressSingleResult::SocketStateChanged => socket_changed = true,
                }
            }
        }
        socket_changed
    }

    /// Polls the NIC using SPDK-style RX/TX doorbell coalescing, advances
    /// `smoltcp` (both ingress and egress with microsecond timer precision),
    /// drives DHCPv4 (on primary Queue 0) or syncs [`SharedIpConfig`] (on
    /// secondary RSS queues), and activates optional static fallback.
    pub fn poll(&mut self) -> NetPollOutcome {
        let now_ns = now().as_nanos();
        let uptime_ms = now_ns / 1_000_000;
        let ts = SmolInstant::from_micros((now_ns / 1_000) as i64);

        self.sync_shared_arp(ts);
        let rx_before = self.nic.rx_packets();
        let tx_before = self.nic.tx_packets();
        self.nic.begin_batch();
        let (steered_n, steered_changed) = self.drain_steered_ingress(ts);
        let mut socket_changed = steered_changed || self.drain_nic_ingress_inner(ts);
        for _ in 0..MAX_EGRESS_BURST {
            match self.iface.poll_egress(ts, &mut self.nic, &mut self.sockets) {
                PollResult::None => break,
                PollResult::SocketStateChanged => socket_changed = true,
            }
        }
        self.nic.commit_batch();
        if steered_n > 0 || self.nic.rx_packets() != rx_before || self.nic.tx_packets() != tx_before
        {
            self.last_activity_ns = now_ns;
        }

        let ip_change = self.advance_ip_config(uptime_ms);
        self.sync_shared_arp(ts);

        NetPollOutcome {
            uptime_ms,
            socket_changed,
            ip_change,
        }
    }

    /// Single-pass ingress half of the reactor loop: drains up to 64 inbound
    /// Ethernet frames into `smoltcp` sockets with microsecond timestamps and
    /// advances DHCPv4 / [`SharedIpConfig`], **without** running socket egress.
    ///
    /// Pair with [`Self::flush_egress`] after application handlers queue replies
    /// so TCP ACKs piggyback directly onto response segments and NIC doorbells
    /// are not rung twice per request.
    pub fn poll_ingress(&mut self) -> NetPollOutcome {
        let now_ns = now().as_nanos();
        let uptime_ms = now_ns / 1_000_000;
        let ts = SmolInstant::from_micros((now_ns / 1_000) as i64);

        self.sync_shared_arp(ts);
        let rx_before = self.nic.rx_packets();
        let tx_before = self.nic.tx_packets();
        self.nic.begin_batch();
        let (steered_n, steered_changed) = self.drain_steered_ingress(ts);
        let socket_changed = steered_changed || self.drain_nic_ingress_inner(ts);
        self.nic.commit_batch();
        if steered_n > 0 || self.nic.rx_packets() != rx_before || self.nic.tx_packets() != tx_before
        {
            self.last_activity_ns = now_ns;
        }

        let ip_change = self.advance_ip_config(uptime_ms);
        self.sync_shared_arp(ts);

        NetPollOutcome {
            uptime_ms,
            socket_changed,
            ip_change,
        }
    }

    /// Immediately flushes queued outbound TCP/UDP frames onto the NIC DMA TX
    /// ring (running both ingress and egress), returning `(uptime_ms, socket_changed)`.
    pub fn flush(&mut self) -> (u64, bool) {
        let now_ns = now().as_nanos();
        let flush_ms = now_ns / 1_000_000;
        let ts = SmolInstant::from_micros((now_ns / 1_000) as i64);
        let rx_before = self.nic.rx_packets();
        let tx_before = self.nic.tx_packets();
        self.nic.begin_batch();
        let (steered_n, steered_changed) = self.drain_steered_ingress(ts);
        let mut socket_changed = steered_changed || self.drain_nic_ingress_inner(ts);
        for _ in 0..MAX_EGRESS_BURST {
            match self.iface.poll_egress(ts, &mut self.nic, &mut self.sockets) {
                PollResult::None => break,
                PollResult::SocketStateChanged => socket_changed = true,
            }
        }
        self.nic.commit_batch();
        if steered_n > 0 || self.nic.rx_packets() != rx_before || self.nic.tx_packets() != tx_before
        {
            self.last_activity_ns = now_ns;
        }
        (flush_ms, socket_changed)
    }

    /// Single-pass egress half paired with [`Self::poll_ingress`]: drains all
    /// queued TCP/UDP replies (piggybacking ACKs) and advances protocol timers
    /// with a single coalesced TX MMIO doorbell write, without re-scanning RX.
    pub fn flush_egress(&mut self) -> (u64, bool) {
        let now_ns = now().as_nanos();
        let flush_ms = now_ns / 1_000_000;
        let ts = SmolInstant::from_micros((now_ns / 1_000) as i64);
        let tx_before = self.nic.tx_packets();
        let mut any_changed = false;
        self.nic.begin_batch();
        for _ in 0..MAX_EGRESS_BURST {
            match self.iface.poll_egress(ts, &mut self.nic, &mut self.sockets) {
                PollResult::None => break,
                PollResult::SocketStateChanged => any_changed = true,
            }
        }
        self.nic.commit_batch();
        if self.nic.tx_packets() != tx_before {
            self.last_activity_ns = now_ns;
        }
        (flush_ms, any_changed)
    }

    /// Parks the calling [`glommio_metal_runtime::MetalExecutor`] until either:
    ///
    /// - an immediate packet arrives during the adaptive NAPI [`NetStackConfig::busy_poll_window`]
    ///   (avoiding KVM `HLT` VM-exits and socket timer scans under active load),
    /// - an MSI-X RX interrupt arrives on [`Self::irq_slot`] (zero-polling when idle),
    /// - `smoltcp`'s next internal retransmit/timer deadline expires, or
    /// - `max_budget` elapses.
    ///
    /// Falls back cleanly to bounded timer sleeps (`poll_fallback_interval`)
    /// when running on a NIC without MSI-X. Always disarms NIC RX interrupts
    /// via an RAII drop guard even if this future is cancelled.
    pub async fn wait_for_activity(&mut self, max_budget: Duration) {
        if self.has_rx_pending() {
            return;
        }
        if max_budget.is_zero() {
            yield_now().await;
            return;
        }

        let start_ns = now().as_nanos();
        let mut budget = max_budget;

        // Adaptive NAPI busy-poll window: run before `iface.poll_delay` so active
        // request bursts skip scanning all sockets on every poll iteration.
        if self.busy_poll_window_ns > 0 && self.last_activity_ns > 0 {
            let since_act = start_ns.saturating_sub(self.last_activity_ns);
            if since_act < self.busy_poll_window_ns {
                let budget_ns = u64::try_from(budget.as_nanos()).unwrap_or(u64::MAX);
                let spin_ns = (self.busy_poll_window_ns - since_act).min(budget_ns);
                let deadline_ns = start_ns.saturating_add(spin_ns);
                let mut spins = 0u32;
                while now().as_nanos() < deadline_ns {
                    if self.has_rx_pending() {
                        return;
                    }
                    spins += 1;
                    if spins.is_multiple_of(64) && glommio_metal_runtime::need_preempt() {
                        yield_now().await;
                        return;
                    }
                    // Intentionally avoid `PAUSE` (`core::hint::spin_loop`) here:
                    // we are waiting on host DMA (`used.idx`), not a guest spinlock,
                    // and tight `PAUSE` loops trigger KVM PLE / SVM pause-filter VM-exits.
                }
                if self.has_rx_pending() {
                    return;
                }
                let elapsed = Duration::from_nanos(now().as_nanos().saturating_sub(start_ns));
                budget = budget.saturating_sub(elapsed);
                if budget.is_zero() {
                    return;
                }
            }
        }

        let after_spin_ns = now().as_nanos();
        let ts = SmolInstant::from_micros((after_spin_ns / 1_000) as i64);
        if let Some(smol_delay) = self.iface.poll_delay(ts, &self.sockets) {
            budget = budget.min(Duration::from_micros(smol_delay.total_micros()));
        }

        if budget.is_zero() {
            yield_now().await;
            return;
        }

        // Push any lazy VirtIO RX refills before parking the core in `HLT`.
        self.nic.flush_rx_doorbell();

        if self.nic.msix_enabled() {
            let slot = self.irq_slot;
            let nic = &self.nic;
            let _disarm = DisarmOnDrop(nic);
            let irq_wait = wait_for_device_irq(slot, || {
                nic.arm_rx_irq();
                nic.has_rx_pending()
            });
            let steer_recv = self.steer_rx.as_mut().map(MetalReceiver::recv);
            let combined = WaitNetOrSteer {
                irq_wait,
                steer_recv,
                steered_staged: &mut self.steered_staged,
            };
            let _ = timeout(budget, combined).await;
        } else if let Some(ref mut rx) = self.steer_rx {
            if let Ok(Some(frame)) = timeout(budget.min(self.poll_fallback_interval), rx.recv()).await
            {
                self.steered_staged = Some(frame);
            }
        } else {
            sleep(budget.min(self.poll_fallback_interval)).await;
        }
    }
}

/// `Send` handle carrying a secondary hardware RSS NIC queue (`queue_index >= 1`)
/// to an AP core, where calling [`Self::into_stack`] creates a completely
/// lock-free per-core [`MetalNetStack`] synchronized to Core 0's IPv4 lease.
#[derive(Debug)]
pub struct MetalNetWorkerSpec {
    nic: MetalNetSmoltcp,
    local_core: usize,
    irq_slot: u8,
    random_seed: u64,
    poll_fallback_interval: Duration,
    shared_ip: Arc<SharedIpConfig>,
    shared_steer: Option<Arc<SharedRssSteer>>,
    steer_rx: Option<MetalReceiver<Vec<u8>>>,
    steer_txs: Option<Arc<[MetalSender<Vec<u8>>]>>,
}

impl MetalNetWorkerSpec {
    /// 0-based hardware NIC RX/TX queue pair index (`>= 1`).
    #[inline]
    pub const fn queue_index(&self) -> u16 {
        self.nic.queue_index()
    }

    /// Runtime device IRQ slot (`0..64`) bound to this worker queue's MSI-X vector.
    #[inline]
    pub const fn irq_slot(&self) -> u8 {
        self.irq_slot
    }

    /// Materializes this worker queue into a core-local [`MetalNetStack`].
    pub fn into_stack<'a>(self) -> MetalNetStack<'a> {
        let mut stack = MetalNetStack::new_secondary(
            self.nic,
            self.irq_slot,
            self.random_seed,
            self.poll_fallback_interval,
            self.shared_ip,
        );
        if let (Some(shared_steer), Some(steer_rx), Some(steer_txs)) =
            (self.shared_steer, self.steer_rx, self.steer_txs)
        {
            stack.attach_steer_mesh(self.local_core, shared_steer, steer_rx, steer_txs);
        }
        stack
    }
}

/// Multi-core bare-metal network pool pairing Core 0's primary DHCPv4
/// [`MetalNetStack`] with zero or more secondary per-core RSS
/// [`MetalNetWorkerSpec`] handles sharing one lock-free [`SharedIpConfig`].
#[derive(Debug)]
pub struct MetalNetPool<'a> {
    /// Primary Queue 0 network stack running DHCPv4 + static fallback on Core 0.
    pub primary: MetalNetStack<'a>,
    /// Secondary per-core RSS queue specs (`1..net_queue_count`) to transfer to AP cores.
    pub workers: Vec<MetalNetWorkerSpec>,
    /// Lock-free IPv4 lease broadcast shared between `primary` and all `workers`.
    pub shared_ip: Arc<SharedIpConfig>,
    /// Optional lock-free RSS steering filter shared between `primary` and all `workers`.
    pub shared_rss_steer: Option<Arc<SharedRssSteer>>,
}

impl<'a> MetalNetPool<'a> {
    /// Builds a [`MetalNetPool`] directly from `MetalDevices` (`nic`,
    /// `extra_nics`, and `topology`).
    ///
    /// On single-queue hardware (`sq-shared-bsp` / `sq-dedicated-io`), `workers`
    /// is empty with zero overhead; on multi-queue RSS hardware (`mq-per-core` /
    /// `poll-mode`), each secondary NIC queue is paired 1-to-1 with its resolved
    /// MSI-X IRQ slot, a distinct per-queue TCP ISN RNG seed, and optional
    /// cross-core RSS frame steering to Core 0 when `base_config.rss_steer` is set.
    pub fn from_devices<P, E>(
        primary_nic: P,
        extra_nics: E,
        topology: &IoTopologyPlan,
        base_config: NetStackConfig,
    ) -> Self
    where
        P: Into<MetalNetSmoltcp>,
        E: IntoIterator,
        E::Item: Into<MetalNetSmoltcp>,
    {
        let shared_ip = Arc::new(SharedIpConfig::new());
        let primary_slot = topology
            .net_irq_slots
            .first()
            .copied()
            .unwrap_or(base_config.irq_slot);
        let mut primary_cfg = base_config;
        primary_cfg.irq_slot = primary_slot;
        let mut primary = MetalNetStack::new_primary_with_shared_ip(
            primary_nic.into(),
            primary_cfg,
            Some(Arc::clone(&shared_ip)),
        );

        let extra_vec: Vec<MetalNetSmoltcp> = extra_nics.into_iter().map(Into::into).collect();
        let total_queues = 1 + extra_vec.len();
        let (shared_rss_steer, steer_txs, mut worker_rxs) = if total_queues >= 2
            && let Some(steer_cfg) = base_config.rss_steer
        {
            let shared_steer = Arc::new(SharedRssSteer::with_core_count(steer_cfg, total_queues));
            let mut txs = Vec::with_capacity(total_queues);
            let mut rxs = Vec::with_capacity(total_queues);
            for _ in 0..total_queues {
                let (tx, rx) = metal_channel::<Vec<u8>>(RSS_STEER_QUEUE_CAP);
                txs.push(tx);
                rxs.push(Some(rx));
            }
            let txs_arc: Arc<[MetalSender<Vec<u8>>]> = Arc::from(txs);
            let rx0 = rxs[0].take().expect("core 0 steer rx");
            primary.attach_steer_mesh(0, Arc::clone(&shared_steer), rx0, Arc::clone(&txs_arc));
            (Some(shared_steer), Some(txs_arc), rxs)
        } else {
            (None, None, Vec::new())
        };

        let mut workers = Vec::with_capacity(extra_vec.len());
        for (idx, nic) in extra_vec.into_iter().enumerate() {
            let queue_num = idx + 1;
            let irq_slot = topology
                .net_irq_slots
                .get(queue_num)
                .copied()
                .unwrap_or(queue_num as u8);
            // Distinct deterministic per-queue TCP ISN entropy seed.
            let worker_seed = base_config
                .random_seed
                .wrapping_add((queue_num as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let steer_rx = worker_rxs.get_mut(queue_num).and_then(Option::take);
            workers.push(MetalNetWorkerSpec {
                nic,
                local_core: queue_num,
                irq_slot,
                random_seed: worker_seed,
                poll_fallback_interval: base_config.poll_fallback_interval,
                shared_ip: Arc::clone(&shared_ip),
                shared_steer: shared_rss_steer.as_ref().map(Arc::clone),
                steer_rx,
                steer_txs: steer_txs.as_ref().map(Arc::clone),
            });
        }

        Self {
            primary,
            workers,
            shared_ip,
            shared_rss_steer,
        }
    }

    /// Total number of hardware NIC queues managed by this pool (`1 + workers.len()`).
    #[inline]
    pub fn queue_count(&self) -> usize {
        1 + self.workers.len()
    }
}

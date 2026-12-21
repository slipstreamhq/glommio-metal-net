//! Zero-copy, zero-allocation [`smoltcp::phy::Device`] adapters over
//! [`VirtioNet`], [`EnaDevice`], and [`MetalNic`].
//!
//! RX tokens borrow received frames directly out of the NIC's DMA ring and
//! repost the DMA descriptor on drop; TX tokens let `smoltcp` serialize
//! Ethernet/IP/TCP frames straight into pre-allocated DMA TX slots.

#![forbid(unsafe_code)]

use glommio_metal_drivers::{
    EnaDevice, EnaRxBuffer, EnaTx, MetalNic, VirtioNet, VirtioNetTx, VirtioRxBuffer,
};
use smoltcp::{
    phy::{self, Checksum, ChecksumCapabilities, Device, DeviceCapabilities, Medium},
    time::Instant,
};

/// Wraps a [`VirtioNet`] device to implement [`smoltcp::phy::Device`] with
/// zero-copy DMA RX/TX pools.
#[derive(Debug)]
pub struct VirtioNetSmoltcp {
    inner: VirtioNet,
}

impl VirtioNetSmoltcp {
    /// Creates a [`VirtioNetSmoltcp`] adapter around `inner`.
    #[inline]
    pub const fn new(inner: VirtioNet) -> Self {
        Self { inner }
    }

    /// Returns a shared reference to the underlying [`VirtioNet`].
    #[inline]
    pub const fn inner(&self) -> &VirtioNet {
        &self.inner
    }

    /// Returns a mutable reference to the underlying [`VirtioNet`].
    #[inline]
    pub fn inner_mut(&mut self) -> &mut VirtioNet {
        &mut self.inner
    }

    /// Returns the NIC's Ethernet MAC address.
    #[inline]
    pub const fn mac_address(&self) -> [u8; 6] {
        self.inner.mac_address()
    }

    /// Returns `true` if PCIe MSI-X interrupts are enabled for RX.
    #[inline]
    pub const fn msix_enabled(&self) -> bool {
        self.inner.msix_enabled()
    }

    /// Returns `true` if the RX ring has an unconsumed packet.
    #[inline]
    pub fn has_rx_pending(&self) -> bool {
        self.inner.has_rx_pending()
    }

    /// Arms RX MSI-X interrupts before parking.
    #[inline]
    pub fn arm_rx_irq(&self) {
        self.inner.arm_rx_irq();
    }

    /// Suppresses RX MSI-X interrupts during NAPI drain bursts.
    #[inline]
    pub fn disarm_rx_irq(&self) {
        self.inner.disarm_rx_irq();
    }

    /// Returns total TX frames dropped due to ring exhaustion.
    #[inline]
    pub const fn tx_drops(&self) -> u64 {
        self.inner.tx_drops()
    }
}

/// Zero-copy RX Ethernet frame token handed to `smoltcp` directly from the
/// [`VirtioNet`] DMA RX ring.
#[derive(Debug)]
pub struct VirtioRxToken<'a> {
    buf: VirtioRxBuffer<'a>,
}

impl phy::RxToken for VirtioRxToken<'_> {
    fn consume<R, F>(self, f: F) -> R
    where
        F: FnOnce(&[u8]) -> R,
    {
        f(self.buf.as_slice())
    }
}

/// Zero-copy TX Ethernet frame token serializing straight into a [`VirtioNetTx`]
/// DMA buffer slot.
#[derive(Debug)]
pub struct VirtioTxToken<'a> {
    tx: &'a mut VirtioNetTx,
}

impl phy::TxToken for VirtioTxToken<'_> {
    fn consume<R, F>(self, len: usize, f: F) -> R
    where
        F: FnOnce(&mut [u8]) -> R,
    {
        self.tx.send_in_place(len, f)
    }
}

impl Device for VirtioNetSmoltcp {
    type RxToken<'a>
        = VirtioRxToken<'a>
    where
        Self: 'a;
    type TxToken<'a>
        = VirtioTxToken<'a>
    where
        Self: 'a;

    fn receive(&mut self, _timestamp: Instant) -> Option<(Self::RxToken<'_>, Self::TxToken<'_>)> {
        let (buf, tx) = self.inner.receive_zero_copy()?;
        Some((VirtioRxToken { buf }, VirtioTxToken { tx }))
    }

    fn transmit(&mut self, _timestamp: Instant) -> Option<Self::TxToken<'_>> {
        let tx = self.inner.transmit_handle()?;
        Some(VirtioTxToken { tx })
    }

    fn capabilities(&self) -> DeviceCapabilities {
        let mut caps = DeviceCapabilities::default();
        caps.medium = Medium::Ethernet;
        caps.max_transmission_unit = 1514;
        caps.max_burst_size = Some(32);
        let mut csum = ChecksumCapabilities::default();
        if self.inner.tx_csum_offload() {
            csum.tcp = Checksum::Rx;
            csum.udp = Checksum::Rx;
        }
        caps.checksum = csum;
        caps
    }
}

/// Wraps an AWS [`EnaDevice`] to implement [`smoltcp::phy::Device`] with
/// zero-copy DMA RX/TX pools.
#[derive(Debug)]
pub struct EnaSmoltcp {
    inner: EnaDevice,
}

impl EnaSmoltcp {
    /// Creates an [`EnaSmoltcp`] adapter around `inner`.
    #[inline]
    pub const fn new(inner: EnaDevice) -> Self {
        Self { inner }
    }

    /// Returns a shared reference to the underlying [`EnaDevice`].
    #[inline]
    pub const fn inner(&self) -> &EnaDevice {
        &self.inner
    }

    /// Returns a mutable reference to the underlying [`EnaDevice`].
    #[inline]
    pub fn inner_mut(&mut self) -> &mut EnaDevice {
        &mut self.inner
    }

    /// Returns the NIC's Ethernet MAC address.
    #[inline]
    pub const fn mac_address(&self) -> [u8; 6] {
        self.inner.mac_address()
    }

    /// Returns `true` if PCIe MSI-X interrupts are enabled for RX.
    #[inline]
    pub const fn msix_enabled(&self) -> bool {
        self.inner.msix_enabled()
    }

    /// Returns `true` if the RX CQ has an unconsumed packet.
    #[inline]
    pub fn has_rx_pending(&self) -> bool {
        self.inner.has_rx_pending()
    }

    /// Unmasks RX CQ MSI-X interrupts before parking.
    #[inline]
    pub fn arm_rx_irq(&self) {
        self.inner.arm_rx_irq();
    }

    /// Masks RX CQ MSI-X interrupts during NAPI drain bursts.
    #[inline]
    pub fn disarm_rx_irq(&self) {
        self.inner.disarm_rx_irq();
    }

    /// Returns total TX frames dropped due to ring exhaustion.
    #[inline]
    pub const fn tx_drops(&self) -> u64 {
        self.inner.tx_drops()
    }
}

/// Zero-copy RX Ethernet frame token handed from [`EnaDevice`] to `smoltcp`.
#[derive(Debug)]
pub struct EnaRxToken<'a> {
    buf: EnaRxBuffer<'a>,
}

impl phy::RxToken for EnaRxToken<'_> {
    fn consume<R, F>(self, f: F) -> R
    where
        F: FnOnce(&[u8]) -> R,
    {
        f(self.buf.as_slice())
    }
}

/// Zero-copy TX Ethernet frame token serializing straight into an [`EnaTx`]
/// DMA buffer slot.
#[derive(Debug)]
pub struct EnaTxToken<'a> {
    tx: &'a mut EnaTx,
}

impl phy::TxToken for EnaTxToken<'_> {
    fn consume<R, F>(self, len: usize, f: F) -> R
    where
        F: FnOnce(&mut [u8]) -> R,
    {
        self.tx.send_in_place(len, f)
    }
}

impl Device for EnaSmoltcp {
    type RxToken<'a>
        = EnaRxToken<'a>
    where
        Self: 'a;
    type TxToken<'a>
        = EnaTxToken<'a>
    where
        Self: 'a;

    fn receive(&mut self, _timestamp: Instant) -> Option<(Self::RxToken<'_>, Self::TxToken<'_>)> {
        let (buf, tx) = self.inner.receive_zero_copy()?;
        Some((EnaRxToken { buf }, EnaTxToken { tx }))
    }

    fn transmit(&mut self, _timestamp: Instant) -> Option<Self::TxToken<'_>> {
        let tx = self.inner.transmit_handle()?;
        Some(EnaTxToken { tx })
    }

    fn capabilities(&self) -> DeviceCapabilities {
        let mut caps = DeviceCapabilities::default();
        caps.medium = Medium::Ethernet;
        caps.max_transmission_unit = 1514;
        caps.max_burst_size = Some(32);
        caps.checksum = ChecksumCapabilities::default();
        caps
    }
}

/// Zero-copy [`smoltcp::phy::Device`] wrapper over Layer 2 [`MetalNic`].
#[derive(Debug)]
pub struct MetalNetSmoltcp {
    nic: MetalNic,
}

impl From<MetalNic> for MetalNetSmoltcp {
    #[inline]
    fn from(nic: MetalNic) -> Self {
        Self { nic }
    }
}

impl MetalNetSmoltcp {
    /// Wraps a Layer 2 [`MetalNic`] in a `smoltcp` device adapter.
    #[inline]
    pub const fn new(nic: MetalNic) -> Self {
        Self { nic }
    }

    /// Returns a shared reference to the underlying [`MetalNic`].
    #[inline]
    pub const fn inner(&self) -> &MetalNic {
        &self.nic
    }

    /// Returns a mutable reference to the underlying [`MetalNic`].
    #[inline]
    pub fn inner_mut(&mut self) -> &mut MetalNic {
        &mut self.nic
    }

    /// Returns the active NIC's 6-byte Ethernet MAC address.
    #[inline]
    pub const fn mac_address(&self) -> [u8; 6] {
        self.nic.mac_address()
    }

    /// Returns the 0-based hardware RX/TX queue pair index owned by this NIC handle.
    #[inline]
    pub const fn queue_index(&self) -> u16 {
        self.nic.queue_index()
    }

    /// Returns a human-readable driver label (`"virtio-net"` or `"aws-ena"`).
    #[inline]
    pub const fn driver_name(&self) -> &'static str {
        self.nic.driver_name()
    }

    /// Returns `true` if PCIe MSI-X interrupts are active for RX on this NIC.
    #[inline]
    pub const fn msix_enabled(&self) -> bool {
        self.nic.msix_enabled()
    }

    /// Returns `true` if the NIC RX ring currently has at least one pending packet.
    #[inline]
    pub fn has_rx_pending(&self) -> bool {
        self.nic.has_rx_pending()
    }

    /// Arms NIC RX MSI-X interrupts right before checking [`Self::has_rx_pending`] and parking.
    #[inline]
    pub fn arm_rx_irq(&self) {
        self.nic.arm_rx_irq();
    }

    /// Suppresses NIC RX MSI-X interrupts during NAPI packet drain bursts.
    #[inline]
    pub fn disarm_rx_irq(&self) {
        self.nic.disarm_rx_irq();
    }

    /// Returns total TX frames dropped due to ring exhaustion.
    #[inline]
    pub const fn tx_drops(&self) -> u64 {
        self.nic.tx_drops()
    }

    /// Returns `true` if hardware/hypervisor TX L4 checksum offload is active.
    #[inline]
    pub const fn tx_csum_offload(&self) -> bool {
        self.nic.tx_csum_offload()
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

    /// Total RX + TX PCIe MMIO doorbell writes issued on this queue.
    #[inline]
    pub const fn doorbell_rings(&self) -> u64 {
        self.nic.doorbell_rings()
    }

    /// Begins an SPDK-style batched poll/flush window.
    #[inline]
    pub fn begin_batch(&mut self) {
        self.nic.begin_batch();
    }

    /// Commits any deferred RX/TX MMIO doorbell writes from the current batch.
    #[inline]
    pub fn commit_batch(&mut self) {
        self.nic.commit_batch();
    }

    /// Force-rings the RX MMIO doorbell if any lazy RX refills are pending.
    #[inline]
    pub fn flush_rx_doorbell(&mut self) {
        self.nic.flush_rx_doorbell();
    }
}

/// Zero-copy RX Ethernet frame token for [`MetalNetSmoltcp`].
#[derive(Debug)]
pub enum MetalRxToken<'a> {
    /// Zero-copy DMA buffer from [`VirtioNet`].
    Virtio(VirtioRxBuffer<'a>),
    /// Zero-copy DMA buffer from [`EnaDevice`] or `EnaQueuePair`.
    Ena(EnaRxBuffer<'a>),
}

impl MetalRxToken<'_> {
    /// Borrows the raw Ethernet frame bytes directly from the NIC DMA ring.
    #[inline]
    pub(crate) fn as_slice(&self) -> &[u8] {
        match self {
            Self::Virtio(buf) => buf.as_slice(),
            Self::Ena(buf) => buf.as_slice(),
        }
    }
}

impl phy::RxToken for MetalRxToken<'_> {
    fn consume<R, F>(self, f: F) -> R
    where
        F: FnOnce(&[u8]) -> R,
    {
        match self {
            Self::Virtio(buf) => f(buf.as_slice()),
            Self::Ena(buf) => f(buf.as_slice()),
        }
    }
}

/// Zero-copy TX Ethernet frame token for [`MetalNetSmoltcp`].
#[derive(Debug)]
pub enum MetalTxToken<'a> {
    /// Transmit straight into [`VirtioNetTx`] DMA slots.
    Virtio(&'a mut VirtioNetTx),
    /// Transmit straight into [`EnaTx`] DMA slots.
    Ena(&'a mut EnaTx),
}

impl phy::TxToken for MetalTxToken<'_> {
    fn consume<R, F>(self, len: usize, f: F) -> R
    where
        F: FnOnce(&mut [u8]) -> R,
    {
        match self {
            Self::Virtio(tx) => tx.send_in_place(len, f),
            Self::Ena(tx) => tx.send_in_place(len, f),
        }
    }
}

impl Device for MetalNetSmoltcp {
    type RxToken<'a>
        = MetalRxToken<'a>
    where
        Self: 'a;
    type TxToken<'a>
        = MetalTxToken<'a>
    where
        Self: 'a;

    fn receive(&mut self, _timestamp: Instant) -> Option<(Self::RxToken<'_>, Self::TxToken<'_>)> {
        match &mut self.nic {
            MetalNic::Virtio(n) => {
                let (buf, tx) = n.receive_zero_copy()?;
                Some((MetalRxToken::Virtio(buf), MetalTxToken::Virtio(tx)))
            }
            MetalNic::Ena(n) => {
                let (buf, tx) = n.receive_zero_copy()?;
                Some((MetalRxToken::Ena(buf), MetalTxToken::Ena(tx)))
            }
            MetalNic::EnaQueue(n) => {
                let (buf, tx) = n.receive_zero_copy()?;
                Some((MetalRxToken::Ena(buf), MetalTxToken::Ena(tx)))
            }
        }
    }

    fn transmit(&mut self, _timestamp: Instant) -> Option<Self::TxToken<'_>> {
        match &mut self.nic {
            MetalNic::Virtio(n) => n.transmit_handle().map(MetalTxToken::Virtio),
            MetalNic::Ena(n) => n.transmit_handle().map(MetalTxToken::Ena),
            MetalNic::EnaQueue(n) => n.transmit_handle().map(MetalTxToken::Ena),
        }
    }

    fn capabilities(&self) -> DeviceCapabilities {
        let mut caps = DeviceCapabilities::default();
        caps.medium = Medium::Ethernet;
        caps.max_transmission_unit = 1514;
        caps.max_burst_size = Some(32);
        let mut csum = ChecksumCapabilities::default();
        if self.tx_csum_offload() {
            csum.tcp = Checksum::Rx;
            csum.udp = Checksum::Rx;
        }
        caps.checksum = csum;
        caps
    }
}

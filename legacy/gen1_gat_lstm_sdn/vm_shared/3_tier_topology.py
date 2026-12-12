#!/usr/bin/env python3
from mininet.topo import Topo
from mininet.net import Mininet
from mininet.node import OVSKernelSwitch, RemoteController, Node
from mininet.cli import CLI
from mininet.log import setLogLevel, info



class LinuxRouter(Node):
    """A Node with IP forwarding enabled."""
    def config(self, **params):
        super(LinuxRouter, self).config(**params)
        # Enable IP forwarding
        self.cmd('sysctl net.ipv4.ip_forward=1')

    def terminate(self):
        # Disable IP forwarding on termination
        self.cmd('sysctl net.ipv4.ip_forward=0')
        super(LinuxRouter, self).terminate()


class ThreeTierTopo(Topo):
    """3-tier hierarchical SDN topology with router"""

    def build(self):
        # Core switch
        c1 = self.addSwitch('c1', cls=OVSKernelSwitch, protocols='OpenFlow13')

        # Distribution switches
        d1 = self.addSwitch('d1', cls=OVSKernelSwitch, protocols='OpenFlow13')
        d2 = self.addSwitch('d2', cls=OVSKernelSwitch, protocols='OpenFlow13')

        # Access switches
        a1 = self.addSwitch('a1', cls=OVSKernelSwitch, protocols='OpenFlow13')
        a2 = self.addSwitch('a2', cls=OVSKernelSwitch, protocols='OpenFlow13')
        a3 = self.addSwitch('a3', cls=OVSKernelSwitch, protocols='OpenFlow13')
        a4 = self.addSwitch('a4', cls=OVSKernelSwitch, protocols='OpenFlow13')

        # Router node with initial IP on first subnet
        r1 = self.addHost('r1', cls=LinuxRouter, ip='10.0.1.254/24')

        # Hosts with IPs and default route via router interface
        h1 = self.addHost('h1', ip='10.0.1.1/24', defaultRoute='via 10.0.1.254')
        h2 = self.addHost('h2', ip='10.0.1.2/24', defaultRoute='via 10.0.1.254')

        h3 = self.addHost('h3', ip='10.0.2.1/24', defaultRoute='via 10.0.2.254')
        h4 = self.addHost('h4', ip='10.0.2.2/24', defaultRoute='via 10.0.2.254')

        h5 = self.addHost('h5', ip='10.0.3.1/24', defaultRoute='via 10.0.3.254')
        h6 = self.addHost('h6', ip='10.0.3.2/24', defaultRoute='via 10.0.3.254')

        h7 = self.addHost('h7', ip='10.0.4.1/24', defaultRoute='via 10.0.4.254')
        h8 = self.addHost('h8', ip='10.0.4.2/24', defaultRoute='via 10.0.4.254')

        # Build core to distribution links
        self.addLink(c1, d1)
        self.addLink(c1, d2)

        # Build distribution to access links
        self.addLink(d1, a1)
        self.addLink(d1, a2)
        self.addLink(d2, a3)
        self.addLink(d2, a4)

        # Build access to hosts links
        self.addLink(a1, h1)
        self.addLink(a1, h2)
        self.addLink(a2, h3)
        self.addLink(a2, h4)
        self.addLink(a3, h5)
        self.addLink(a3, h6)
        self.addLink(a4, h7)
        self.addLink(a4, h8)

        # Router links to access switches with specific IP interfaces
        self.addLink(r1, a1, intfName1='r1-eth1', params1={'ip': '10.0.1.254/24'})
        self.addLink(r1, a2, intfName1='r1-eth2', params1={'ip': '10.0.2.254/24'})
        self.addLink(r1, a3, intfName1='r1-eth3', params1={'ip': '10.0.3.254/24'})
        self.addLink(r1, a4, intfName1='r1-eth4', params1={'ip': '10.0.4.254/24'})


def run_3_tier_topo():
    # Set up remote controller, adjust IP/port if needed
    c0 = RemoteController('c0', ip='127.0.0.1', port=6633)

    topo = ThreeTierTopo()
    net = Mininet(topo=topo,
                  switch=OVSKernelSwitch,
                  controller=c0,
                  autoSetMacs=True,
                  autoStaticArp=True,
                  build=False,
                  waitConnected=True)

    info('*** Starting network\n')
    net.start()

    # Enable IP forwarding on router and add connected routes explicitly (optional)
    r1 = net.get('r1')
    r1.cmd('sysctl -w net.ipv4.ip_forward=1')
    r1.cmd('ip route add 10.0.1.0/24 dev r1-eth1')
    r1.cmd('ip route add 10.0.2.0/24 dev r1-eth2')
    r1.cmd('ip route add 10.0.3.0/24 dev r1-eth3')
    r1.cmd('ip route add 10.0.4.0/24 dev r1-eth4')

    info('*** Running CLI\n')
    CLI(net)

    info('*** Stopping network\n')
    net.stop()


if __name__ == '__main__':
    setLogLevel('info')
    run_3_tier_topo()

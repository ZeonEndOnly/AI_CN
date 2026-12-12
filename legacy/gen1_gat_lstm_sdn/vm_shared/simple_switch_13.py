# l3_aware_switch.py
#
# This Ryu application acts as a Layer 3-aware switch. It learns MAC addresses
# like a Layer 2 switch, but also maintains an ARP table to map IP addresses
# to MAC addresses. This allows it to handle routed traffic in a multi-subnet
# topology.

from ryu.base import app_manager
from ryu.controller import ofp_event
from ryu.controller.handler import CONFIG_DISPATCHER, MAIN_DISPATCHER
from ryu.controller.handler import set_ev_cls
from ryu.ofproto import ofproto_v1_3
from ryu.lib.packet import packet, ethernet, ether_types, arp, ipv4, icmp

class L3AwareSwitch(app_manager.RyuApp):
    OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]

    def __init__(self, *args, **kwargs):
        super(L3AwareSwitch, self).__init__(*args, **kwargs)
        # MAC to port table: {dpid: {mac: port}}
        self.mac_to_port = {}
        # ARP table: {ip: mac}
        self.arp_table = {}

    @set_ev_cls(ofp_event.EventOFPSwitchFeatures, CONFIG_DISPATCHER)
    def switch_features_handler(self, ev):
        """
        Install the default table-miss flow entry when a switch connects.
        """
        datapath = ev.msg.datapath
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser

        match = parser.OFPMatch()
        actions = [parser.OFPActionOutput(ofproto.OFPP_CONTROLLER,
                                          ofproto.OFPCML_NO_BUFFER)]
        self.add_flow(datapath, 0, match, actions)
        self.logger.info("Switch %s connected. Installed table-miss flow.", datapath.id)

    def add_flow(self, datapath, priority, match, actions):
        """
        Helper function to add a flow entry to a switch.
        """
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        inst = [parser.OFPInstructionActions(ofproto.OFPIT_APPLY_ACTIONS, actions)]
        mod = parser.OFPFlowMod(datapath=datapath, priority=priority,
                                match=match, instructions=inst)
        datapath.send_msg(mod)

    @set_ev_cls(ofp_event.EventOFPPacketIn, MAIN_DISPATCHER)
    def _packet_in_handler(self, ev):
        """
        Main packet handling logic. Decides whether to handle ARP or IP packets.
        """
        msg = ev.msg
        datapath = msg.datapath
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        in_port = msg.match['in_port']

        pkt = packet.Packet(msg.data)
        eth = pkt.get_protocol(ethernet.ethernet)

        if eth.ethertype == ether_types.ETH_TYPE_LLDP:
            # ignore lldp packet
            return

        # Handle ARP packets
        if eth.ethertype == ether_types.ETH_TYPE_ARP:
            self.handle_arp(datapath, in_port, pkt)
            return

        # Handle IP packets
        if eth.ethertype == ether_types.ETH_TYPE_IP:
            self.handle_ip(datapath, in_port, pkt)
            return

    def handle_arp(self, datapath, port, pkt):
        """
        Handles ARP logic. Learns IP-to-MAC mappings and replies to ARP requests
        if the destination is known.
        """
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        
        arp_pkt = pkt.get_protocol(arp.arp)
        src_ip = arp_pkt.src_ip
        src_mac = arp_pkt.src_mac
        dst_ip = arp_pkt.dst_ip

        # Learn the IP-to-MAC mapping from the ARP packet
        if src_ip not in self.arp_table:
            self.arp_table[src_ip] = src_mac
            self.logger.info("ARP table learned: %s -> %s", src_ip, src_mac)

        # If it's an ARP request for a known IP, craft a reply
        if arp_pkt.opcode == arp.ARP_REQUEST and dst_ip in self.arp_table:
            dst_mac = self.arp_table[dst_ip]
            self.logger.info("Replying to ARP request for %s", dst_ip)

            # Create ARP reply packet
            reply_pkt = packet.Packet()
            reply_pkt.add_protocol(ethernet.ethernet(ethertype=ether_types.ETH_TYPE_ARP,
                                                     dst=src_mac,
                                                     src=dst_mac))
            reply_pkt.add_protocol(arp.arp(opcode=arp.ARP_REPLY,
                                           src_mac=dst_mac,
                                           src_ip=dst_ip,
                                           dst_mac=src_mac,
                                           dst_ip=src_ip))
            reply_pkt.serialize()

            # Send the ARP reply back out the port it came in on
            actions = [parser.OFPActionOutput(port)]
            out = parser.OFPPacketOut(datapath=datapath,
                                      buffer_id=ofproto.OFP_NO_BUFFER,
                                      in_port=ofproto.OFPP_CONTROLLER,
                                      actions=actions, data=reply_pkt.data)
            datapath.send_msg(out)
        else:
            # For other ARP packets (like requests for unknown IPs), flood them
            self.flood_packet(datapath, pkt, port)

    def handle_ip(self, datapath, port, pkt):
        """
        Handles IP packet forwarding. Installs flow rules based on IP destinations.
        """
        eth = pkt.get_protocol(ethernet.ethernet)
        dpid = datapath.id
        src = eth.src
        dst = eth.dst

        self.mac_to_port.setdefault(dpid, {})

        # Learn source MAC to port mapping
        if src not in self.mac_to_port[dpid]:
            self.mac_to_port[dpid][src] = port
            self.logger.info("L2 table learned: MAC %s is on port %s for switch %s", src, port, dpid)

        # If destination MAC is known, find the output port and install a flow
        if dst in self.mac_to_port[dpid]:
            out_port = self.mac_to_port[dpid][dst]
            actions = [datapath.ofproto_parser.OFPActionOutput(out_port)]
            match = datapath.ofproto_parser.OFPMatch(in_port=port, eth_dst=dst)
            self.add_flow(datapath, 1, match, actions)
            self.send_packet(datapath, port, pkt, actions)
        else:
            # If destination MAC is unknown, flood the packet
            self.flood_packet(datapath, pkt, port)

    def flood_packet(self, datapath, pkt, in_port):
        """
        Floods a packet to all ports except the input port.
        """
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        actions = [parser.OFPActionOutput(ofproto.OFPP_FLOOD)]
        self.send_packet(datapath, in_port, pkt, actions)
        self.logger.debug("Flooding packet on switch %s", datapath.id)

    def send_packet(self, datapath, in_port, pkt, actions):
        """
        Sends a packet out of a switch.
        """
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        data = pkt.data
        out = parser.OFPPacketOut(datapath=datapath,
                                  buffer_id=ofproto.OFP_NO_BUFFER,
                                  in_port=in_port,
                                  actions=actions, data=data)
        datapath.send_msg(out)

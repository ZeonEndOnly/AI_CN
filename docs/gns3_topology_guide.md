# GNS3 Topology Guide for the A-SOC Project

This guide provides a blueprint for creating the network topology for our Autonomous Security Operations Center (A-SOC) project in GNS3. This network is designed to be a realistic, yet manageable, environment for testing intrusion detection, automated response, and Zero Trust principles.

---

### 1. Required GNS3 Components (Appliances)

Before you begin, you need to ensure the following types of appliances are imported into GNS3. You can find these in the GNS3 marketplace or import them manually.

1.  **Router:** A basic router image. A Cisco c7200 image is a common and versatile choice if you have one. A Linux-based router (e.g., using VyOS) is also an excellent open-source option. This will act as our edge router.
2.  **Firewall (Optional but Recommended):** A firewall appliance like pfSense or FortiGate VM. This is for more advanced policy enforcement between zones. If you don't have one, we can use the router's access-control lists (ACLs) for basic filtering initially.
3.  **Open vSwitch:** This is **critical**. GNS3 includes an "Ethernet switch" by default, but the **Open vSwitch** appliance is essential for our SDN-based data collection. It allows an external controller (our A-SOC) to manage network flows.
4.  **Linux Host:** A lightweight Linux virtual machine. A **Docker container with a Linux image (e.g., `ubuntu:latest`)** is highly recommended for efficiency, or a small VM like **Tiny Core Linux**. We will use multiple instances of this for our clients, servers, and the attacker.
5.  **GNS3 "Cloud" Connector:** This is a built-in GNS3 component used to connect the emulated network to your host machine's network, giving it access to the internet if desired, and allowing us to connect our Python scripts to the emulated devices.

---

### 2. Proposed Network Topology Diagram

This diagram shows the conceptual layout. We will create five distinct zones:

1.  **Untrusted Zone (The Internet):** Represents the outside world.
2.  **Attacker Zone:** A dedicated network for the attacker machine.
3.  **DMZ (Demilitarized Zone):** For public-facing services.
4.  **Trusted Zone:** For internal network clients.
5.  **Management Zone:** Where our A-SOC components will logically reside.

```
                                       +---------------------+
                                       | [Cloud] GNS3        |  <-- Your Host PC
                                       +----------+----------+
                                                  |
                               +------------------+-------------------+
                               |  Edge-Router / Firewall (pfSense)   |
                               +------------------+-------------------+
                                   |          |           |           |
+----------------------------------+          |           |           +---------------------------------+
|                                             |           |                                             |
| 192.168.1.0/24                              |           |                                             | 192.168.99.0/24
| (Attacker Zone)                             |           |                                             | (Management Zone)
|                                             |           |                                             |
+---------------+---------------+             |           |             +---------------+---------------+
                |                             |           |                             |
     +----------+----------+                  |           |                  +----------+----------+
     | OVS-Attacker-SW   |                  |           |                  | OVS-Mgmt-SW       |
     +----------+----------+                  |           |                  +----------+----------+
                |                             |           |                             |
     +----------+----------+       +----------+----------+       +----------+----------+
     | [Linux] Attacker-VM |       | OVS-DMZ-SW        |       | OVS-Trusted-SW    |
     +---------------------+       +----------+----------+       +----------+----------+
                                              |                             |
        (Launches attacks)                    |                             |
                                   +----------+----------+       +----------+----------+
                                   | [Linux] Web-Server  |       | [Linux] Client-1    |
                                   +---------------------+       +---------------------+
                                   (172.16.1.0/24 - DMZ)         | [Linux] Client-2    |
                                                                 +---------------------+
                                                              (10.10.10.0/24 - Trusted)
```

---

### 3. Step-by-Step Implementation in GNS3

1.  **Create a New Project:** Open GNS3 and start a new blank project.

2.  **Add the Core Router/Firewall:**
    *   Drag one **Router** (or **Firewall**) appliance into the workspace. This will be our `Edge-Router`.

3.  **Add the Zone Switches:**
    *   Drag four **Open vSwitch** appliances into the workspace.
    *   Rename them: `OVS-Attacker-SW`, `OVS-DMZ-SW`, `OVS-Trusted-SW`, and `OVS-Mgmt-SW`.

4.  **Add the Host Machines:**
    *   Drag three **Linux Host** appliances (e.g., Docker containers) into the workspace.
    *   Rename them: `Attacker-VM`, `Web-Server`, and `Client-1`.
    *   (Optional) Add a second client, `Client-2`, to the Trusted Zone.

5.  **Add the Cloud Connector:**
    *   Drag one **Cloud** connector into the workspace. Configure it to use a network interface on your host machine that has internet access (e.g., your main Ethernet or Wi-Fi adapter). This will connect the `Edge-Router` to the outside world.

6.  **Connect the Devices (Cabling):**
    *   Use the "Add a link" tool in GNS3 to connect the devices:
    *   Connect `Cloud` to `Edge-Router`.
    *   Connect `Edge-Router` to `OVS-Attacker-SW`.
    *   Connect `Edge-Router` to `OVS-DMZ-SW`.
    *   Connect `Edge-Router` to `OVS-Trusted-SW`.
    *   Connect `Edge-Router` to `OVS-Mgmt-SW`.
    *   Connect `Attacker-VM` to `OVS-Attacker-SW`.
    *   Connect `Web-Server` to `OVS-DMZ-SW`.
    *   Connect `Client-1` (and `Client-2`) to `OVS-Trusted-SW`.

7.  **Configure IP Addressing:**
    *   Start all the devices in GNS3.
    *   Open the console for the `Edge-Router`.
    *   Configure each interface on the router to be the gateway for its respective subnet. The commands will vary depending on your router OS, but conceptually:
        *   **Interface to Cloud:** Configure to use DHCP to get an IP from your home network, or assign a static IP.
        *   **Interface to Attacker Zone:** Assign IP `192.168.1.1/24`.
        *   **Interface to DMZ Zone:** Assign IP `172.16.1.1/24`.
        *   **Interface to Trusted Zone:** Assign IP `10.10.10.1/24`.
        *   **Interface to Management Zone:** Assign IP `192.168.99.1/24`.
    *   Open the consoles for the Linux hosts and configure their IP addresses and default gateways:
        *   `Attacker-VM`: IP `192.168.1.10`, Gateway `192.168.1.1`.
        *   `Web-Server`: IP `172.16.1.10`, Gateway `172.16.1.1`.
        *   `Client-1`: IP `10.10.10.10`, Gateway `10.10.10.1`.
        *   `Client-2`: IP `10.10.10.11`, Gateway `10.10.10.1`.

8.  **Basic Firewall Rules (on Edge-Router/Firewall):**
    *   Conceptually, you want rules like:
        *   **ALLOW** traffic from the Internet to `Web-Server` on ports 80/443.
        *   **DENY** all other traffic from the Internet to any internal zone.
        *   **ALLOW** traffic from the Trusted Zone to the Internet.
        *   **DENY** traffic from the Attacker Zone to the Trusted Zone directly.
        *   **ALLOW** traffic from the Management Zone to all other zones for management purposes.

---

### 4. Next Steps After Setup

Once you have this topology built and the hosts can ping their respective gateways and each other according to the firewall rules, we will have successfully created the digital twin.

The next steps from our implementation plan will be to:
1.  Connect our SDN controller to the **Open vSwitch** instances.
2.  Start generating traffic between the clients and servers.
3.  Begin collecting flow data.

Please take your time to build this. Let me know when you have the topology set up and basic connectivity is working.

#include <WiFi.h>

namespace {

constexpr char kSsid[] = "M55_EOG";
constexpr char kPassword[] = "12345678";
constexpr char kHost[] = "192.168.4.1";
constexpr uint16_t kPort = 5000;

WiFiClient g_client;
unsigned long g_lastConnectAttemptMs = 0;

void EnsureWifiConnected()
{
    if (WiFi.status() == WL_CONNECTED)
    {
        return;
    }

    Serial.println("[ESP32] Connecting to M5531 SoftAP...");
    WiFi.mode(WIFI_STA);
    WiFi.begin(kSsid, kPassword);

    while (WiFi.status() != WL_CONNECTED)
    {
        delay(500);
        Serial.print(".");
    }

    Serial.println();
    Serial.print("[ESP32] WiFi connected. IP=");
    Serial.println(WiFi.localIP());
}

void EnsureTcpConnected()
{
    if (g_client.connected())
    {
        return;
    }

    const unsigned long now = millis();
    if ((now - g_lastConnectAttemptMs) < 1000UL)
    {
        return;
    }
    g_lastConnectAttemptMs = now;

    Serial.println("[ESP32] Connecting to TCP server 192.168.4.1:5000 ...");
    g_client.stop();
    if (g_client.connect(kHost, kPort))
    {
        Serial.println("[ESP32] TCP connected");
    }
    else
    {
        Serial.println("[ESP32] TCP connect failed");
    }
}

void HandlePayload(char payload)
{
    if (payload == '1')
    {
        Serial.println("[ESP32] RIGHT -> 1");
    }
    else if (payload == '0')
    {
        Serial.println("[ESP32] LEFT -> 0");
    }
    else
    {
        Serial.print("[ESP32] Unknown payload: ");
        Serial.println(payload);
    }
}

}  // namespace

void setup()
{
    Serial.begin(115200);
    delay(1000);
    EnsureWifiConnected();
}

void loop()
{
    EnsureWifiConnected();
    EnsureTcpConnected();

    while (g_client.connected() && g_client.available() > 0)
    {
        const char payload = static_cast<char>(g_client.read());
        HandlePayload(payload);
    }

    delay(20);
}

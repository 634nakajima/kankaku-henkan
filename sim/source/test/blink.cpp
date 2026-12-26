#include <Arduino.h>
// .hex の読み込みを試すための、よくある「Lチカ」
void setup() { pinMode(LED_BUILTIN, OUTPUT); pinMode(3, OUTPUT); }
void loop() { digitalWrite(LED_BUILTIN, HIGH); for (int i = 0; i < 256; i += 5) { analogWrite(3, i); delay(10); } digitalWrite(LED_BUILTIN, LOW); delay(500); }

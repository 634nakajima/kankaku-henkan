// 感覚変換アプリ 拡張機能：Arduino 用（Arduino IDE に貼る）
// いくつものセンサの値を1行にまとめて送り、届いた数で出力を動かす
//   送る      s1:523,s2:410,ax:-12,ay:30,az:998,gx:1,gy:0,gz:-2
//   受けとる  o1:0〜100、o2:0〜100
#include <Wire.h>
#include <Servo.h>

// ---- ここを、つなぐ物に合わせて書きかえる ----
const int SENSOR[] = {A0, A1};     // センサをつなぐピン。使わないピンは消す
const int NS = sizeof(SENSOR) / sizeof(SENSOR[0]);
const int OUT[] = {5, 6};          // 出力のピン。o1、o2… の順（～の印のピン）
const char KIND[] = {'M', 'L'};    // M＝モーター、L＝LEDや明かり、S＝サーボ
const int NO = sizeof(OUT) / sizeof(OUT[0]);
const int EVERY = 10;              // 何ミリ秒ごとに送るか
// 動きのセンサ（IMU）は、つながっていれば自動で見つけて使う。
// MPU-6050 と LSM6DSOX に対応。つなぐのは SDA・SCL・電源・GND
// ------------------------------------------------

Servo servo[NO];
int power[NO];
unsigned long lastWord = 0, nextSend = 0, lastLook = 0, lastTell = 0;
char line[48];
byte len = 0;
byte imu = 0, addr = 0;            // imu：0 なし　1 MPU-6050　2 LSM6DSOX

void put(byte reg, byte value) {
  Wire.beginTransmission(addr);
  Wire.write(reg);
  Wire.write(value);
  Wire.endTransmission();
}

bool take(byte reg, byte *b, byte n) {
  Wire.beginTransmission(addr);
  Wire.write(reg);
  if (Wire.endTransmission(false)) return false;
  if (Wire.requestFrom(addr, n) != n) return false;
  for (byte i = 0; i < n; i++) b[i] = Wire.read();
  return true;
}

bool here(byte a) {
  Wire.beginTransmission(a);
  return Wire.endTransmission() == 0;
}

void findImu() {
  byte id = 0;
  imu = 0;
  for (addr = 0x6A; addr <= 0x6B; addr++) {
    if (here(addr) && take(0x0F, &id, 1) && id == 0x6C) {
      put(0x12, 0x44);             // 読んでいる途中で値が変わらないようにする
      put(0x10, 0x58);             // 加速度 1秒208回、±4g
      put(0x11, 0x58);             // 回転 1秒208回、±1000度/秒
      imu = 2;
      return;
    }
  }
  for (addr = 0x68; addr <= 0x69; addr++) {
    if (here(addr)) {
      put(0x6B, 0x01);             // 眠っているので起こす
      put(0x1A, 0x03);             // 細かい雑音をならす
      put(0x1B, 0x10);             // 回転 ±1000度/秒
      put(0x1C, 0x08);             // 加速度 ±4g
      imu = 1;
      return;
    }
  }
}

void sendImu(bool first) {         // 加速度は 1000 で 1g、回転は 1秒あたりの度
  static byte misses = 0;
  byte b[14];
  int16_t a[3], g[3];
  if (!take(imu == 1 ? 0x3B : 0x22, b, imu == 1 ? 14 : 12)) {
    if (++misses > 20) { misses = 0; findImu(); }
    return;
  }
  misses = 0;
  for (byte i = 0; i < 3; i++) {
    if (imu == 1) {
      a[i] = (int16_t)(b[i * 2] << 8 | b[i * 2 + 1]);
      g[i] = (int16_t)(b[i * 2 + 8] << 8 | b[i * 2 + 9]);
    } else {
      g[i] = (int16_t)(b[i * 2 + 1] << 8 | b[i * 2]);
      a[i] = (int16_t)(b[i * 2 + 7] << 8 | b[i * 2 + 6]);
    }
  }
  const char *A[] = {"ax", "ay", "az"}, *G[] = {"gx", "gy", "gz"};
  for (byte i = 0; i < 3; i++) {
    if (!(first && i == 0)) Serial.print(',');
    Serial.print(A[i]);
    Serial.print(':');
    Serial.print(imu == 1 ? a[i] / 8.192 : a[i] * 0.122, 0);
  }
  for (byte i = 0; i < 3; i++) {
    Serial.print(',');
    Serial.print(G[i]);
    Serial.print(':');
    Serial.print(imu == 1 ? g[i] / 32.8 : g[i] * 0.035, 1);
  }
}

void drive(int i, int value) {
  power[i] = constrain(value, 0, 100);
  if (KIND[i] == 'S') servo[i].write(map(power[i], 0, 100, 0, 180));
  else analogWrite(OUT[i], map(power[i], 0, 100, 0, 255));
}

void obey() {                      // 「o1:63」や「o1:63,o2:0」を読む
  for (char *p = strtok(line, ","); p; p = strtok(NULL, ",")) {
    if (p[0] != 'o' || p[2] != ':') continue;
    int i = p[1] - '1';
    if (i >= 0 && i < NO) {
      drive(i, atoi(p + 3));
      lastWord = millis();
    }
  }
}

void tell() {                      // 出力の種類をアプリに知らせる「# out o1=motor,o2=light」
  Serial.print(F("# out "));
  for (int i = 0; i < NO; i++) {
    if (i) Serial.print(',');
    Serial.print('o');
    Serial.print(i + 1);
    Serial.print('=');
    Serial.print(KIND[i] == 'S' ? F("servo") : KIND[i] == 'L' ? F("light") : F("motor"));
  }
  Serial.println();
}

void setup() {
  Serial.begin(115200);
  for (int i = 0; i < NO; i++) {
    if (KIND[i] == 'S') servo[i].attach(OUT[i]);
    else pinMode(OUT[i], OUTPUT);
    drive(i, 0);
  }
  Wire.begin();
  Wire.setClock(400000);
#ifdef WIRE_HAS_TIMEOUT
  Wire.setWireTimeout(3000, true); // 線が外れても止まらないようにする
#endif
  delay(100);
  findImu();
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') {
      line[len] = 0;
      if (len) obey();
      len = 0;
    } else if (len < sizeof(line) - 1) {
      line[len++] = c;
    }
  }

  // 0.5秒たよりがなければ、モーターやLEDを止める（サーボは、いまの角度のまま）
  if (millis() - lastWord > 500) {
    for (int i = 0; i < NO; i++) if (power[i] && KIND[i] != 'S') drive(i, 0);
  }

  if ((long)(millis() - nextSend) >= 0) {
    nextSend = millis() + EVERY;
    for (int i = 0; i < NS; i++) {
      long sum = 0;                // 4回読んで平均し、細かい雑音をならす
      for (int k = 0; k < 4; k++) sum += analogRead(SENSOR[i]);
      if (i) Serial.print(',');
      Serial.print('s');
      Serial.print(i + 1);
      Serial.print(':');
      Serial.print(sum / 4);
    }
    if (imu) {
      sendImu(NS == 0);
    } else if (millis() - lastLook > 2000) {
      lastLook = millis();         // 2秒ごとに、IMU がつながったかを見る
      findImu();
    }
    Serial.println();
    if (millis() - lastTell > 2000) { // 2秒ごと。あとからつないだアプリにも伝わる
      lastTell = millis();
      tell();
    }
  }
}

// CrossCue 拡張機能：Arduino 用（Arduino IDE に貼る）
// いくつものセンサの値を1行にまとめて送り、届いた数で出力を動かす
//   送る      s1:523,s2:410,ax:-12,ay:30,az:998,gx:1,gy:0,gz:-2
//   受けとる  o1:0〜100、o2:0〜100
//             c3:ff8800（NeoPixel の色。明るさもこの中に入っている）
#include <Wire.h>
#include <Servo.h>

// NeoPixel（WS2812 など）を使うときは、次の行の頭の // を消す。
// 先に、Arduino IDE の「ライブラリを管理」で Adafruit NeoPixel を入れておく
//#define NEOPIXEL
#ifdef NEOPIXEL
#include <Adafruit_NeoPixel.h>
#endif

// ---- ここを、つなぐ物に合わせて書きかえる ----
const int SENSOR[] = {A0, A1};     // センサをつなぐピン。使わないピンは消す
const int NS = sizeof(SENSOR) / sizeof(SENSOR[0]);
const int BUTTON[] = {-1};         // ボタンをつなぐピン。b1、b2… の順。使わないときは -1。ボタンは、ピンと GND の間に入れる
const int NB = sizeof(BUTTON) / sizeof(BUTTON[0]);
const int OUT[] = {5, 6};          // 出力のピン。o1、o2… の順（～の印のピン）
const char KIND[] = {'P', 'L'};    // P＝強さ（振動モーター、DCモーター、ペルチェなど）、D＝入/切（リレー、SSRなど）、
                                   // L＝LEDや明かり、S＝サーボ、N＝NeoPixel（1本だけ）。前の版の M は P と同じ
// モーターやリレーは、ピンに直接つながず、ドライバと別の電源を通す
// ステッピングモーターは、R＝回り続ける速さ、A＝角度。逆に回すときは小文字の r、a にする。
// ピンは続いた4本を使い、OUT には最初の番号だけを書く（8 なら、8・9・10・11番を IN1〜IN4 へ）
const int NO = sizeof(OUT) / sizeof(OUT[0]);
const int EVERY = 10;              // 何ミリ秒ごとに送るか
const int FAST = 800;              // ステッピングモーターのいちばん速い速さ（段／秒。約4096段で1回転）
const int TURN = 360;              // A のとき、100 で何度まで回すか
const int PIXELS = 16;             // NeoPixel の粒の数。60 までがおすすめ
const int AMPS = 400;              // NeoPixel に使ってよい電流（mA）。超えそうなときは暗くする。別の電源なら、その電源に合わせる
// 動きのセンサ（IMU）は、つながっていれば自動で見つけて使う。
// MPU-6050 と LSM6DSOX に対応。つなぐのは SDA・SCL・電源・GND
// ------------------------------------------------

Servo servo[NO];
int power[NO];
unsigned long lastWord = 0, nextSend = 0, lastLook = 0, lastTell = 0;
char line[96];
byte len = 0;
byte imu = 0, addr = 0;            // imu：0 なし　1 MPU-6050　2 LSM6DSOX

#ifdef NEOPIXEL
// ---- NeoPixel ----
// 色を送る間（1粒に0.03ミリ秒）は、ほかの仕事が全部止まる。文字の取りこぼしとサーボの震えを防ぐため、
// 1行を読み終わって次の行が来る前で、サーボの合図も出ていない時を選んで送る
Adafruit_NeoPixel strip(PIXELS, 6, NEO_GRB + NEO_KHZ800);
unsigned long tint = 0xFFFFFF;     // いまの色
bool stale = false;                // まだ送っていない色があるか
unsigned long since = 0;

void paint(int value) {            // value％ぶんの粒を、いまの色で光らせる
  long lit = 256L * PIXELS * value / 100;
  unsigned long r = tint >> 16 & 255, g = tint >> 8 & 255, b = tint & 255;
  unsigned long need = (r + g + b) * 20 * ((lit + 255) / 256) / 255;  // 1粒の1色で約20mA
  unsigned long room = max(AMPS - PIXELS, 0);                         // 消えていても、1粒に約1mA使う
  unsigned long k = need > room ? 256UL * room / need : 256;
  for (int i = 0; i < PIXELS; i++) {
    unsigned long q = constrain(lit - 256L * i, 0, 256) * k >> 8;  // 端の粒は、途中の明るさにする
    strip.setPixelColor(i, r * q >> 8, g * q >> 8, b * q >> 8);
  }
  if (!stale) since = millis();
  stale = true;
}

void showWhenCalm() {
  if (!stale || Serial.available() || len) return;
#ifdef __AVR_ATmega328P__
  bool any = false;
  for (int i = 0; i < NO; i++) if (KIND[i] == 'S') { any = true; if (digitalRead(OUT[i]) && millis() - since < 40) return; }
  if (any) {
    noInterrupts();
    unsigned int left = OCR1A - TCNT1;  // サーボの次の合図までの時間（0.5マイクロ秒きざみ）
    interrupts();
    if (left < PIXELS * 60L + 800 && millis() - since < 40) return;
  }
#endif
  strip.show();
  stale = false;
}
#endif
// ----------------------------------------------------------------

// ---- ステッピングモーター（28BYJ-48 と ULN2003 の基板）----
// 1秒に約7800回の合図（タイマー2）の中で、決めた時刻に1段ずつ進める。
// センサを読んだり文字を送ったりしている間も、回り方は変わらない
const int START = 300;             // 止まった所から、いきなり出してよい速さ（段／秒）
const int RAMP = 15;               // それより上は、10ミリ秒ごとにこれだけ速くする
const byte COIL[] = {1, 3, 2, 6, 4, 12, 8, 9};  // IN1〜IN4 に電気を流す順番（8段で1周）
struct StepMotor {
  volatile long at, to;            // いまの位置と、目あての位置（段）
  volatile unsigned int add, part; // add：速さ。part がひとまわりするたびに1段進む
  volatile signed char way;        // 進む向き
  byte phase;
  int now;                         // いまの速さ（段／秒）
  unsigned long rest;              // 止まった時刻
  bool live;                       // コイルに電気が流れているか
};
StepMotor st[NO];

bool spins(int i) { return (KIND[i] | 32) == 'r'; }      // 回り続ける
bool turns(int i) { return (KIND[i] | 32) == 'a'; }      // 角度を決める
bool isStep(int i) { return spins(i) || turns(i); }

void coils(int i, byte bits) {
  for (byte k = 0; k < 4; k++) digitalWrite(OUT[i] + k, bits >> k & 1);
}

ISR(TIMER2_OVF_vect, ISR_NOBLOCK) {
  for (byte i = 0; i < NO; i++) {
    StepMotor &s = st[i];
    if (!s.add) continue;
    unsigned int was = s.part;
    s.part += s.add;
    if (s.part >= was) continue;
    s.at += s.way;
    s.phase = (s.phase + (KIND[i] < 'a' ? s.way : -s.way)) & 7;  // 小文字は逆回り
    coils(i, COIL[s.phase]);
    if (turns(i) && s.at == s.to && s.add <= START * 9L) s.add = 0;  // 速いときは止まりきれないので、行きすぎてから戻る
  }
}

void plan(int i) {                 // 10ミリ秒ごとに、次の速さを決める
  StepMotor &s = st[i];
  int want = 0;
  if (spins(i)) {
    want = (long)FAST * power[i] / 100;
    s.way = 1;
  } else {
    noInterrupts();
    long left = s.to - s.at;
    interrupts();
    signed char way = left < 0 ? -1 : 1;
    left = abs(left);
    long brake = ((long)s.now * s.now - (long)START * START) / (200L * RAMP);
    if (left == 0 && s.now <= START) s.now = 0;          // 着いた
    else if (way != s.way && (s.now || millis() - s.rest < 50)) want = 0;  // 向きを変える前に、いちど止まる
    else { s.way = way; want = left > brake ? FAST : START; }
  }
  if (want > s.now) s.now = min(want, max(s.now + RAMP, START));
  else if (want < s.now) s.now = s.now - RAMP > START ? max(want, s.now - RAMP) : want;
  unsigned int add = (unsigned long)s.now * 839 / 100;   // 65536 ÷ 7812.5 ≒ 8.39
  noInterrupts();
  s.add = add;
  interrupts();
  if (add) {
    if (!s.live) { s.live = true; coils(i, COIL[s.phase]); }
    s.rest = millis();
  } else if (s.live && millis() - s.rest > 200) {        // 止まったら電気を切る（熱くなるのを防ぐ）
    s.live = false;
    coils(i, 0);
  }
}

void beginStep() {                 // タイマー2を1秒に約7800回にする（3番と11番の強さの調節は、そのまま使える）
  TCCR2A = _BV(WGM21) | _BV(WGM20);
  TCCR2B = _BV(CS21);
  TIMSK2 = _BV(TOIE2);
}
// ----------------------------------------------------------------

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
  if (turns(i)) {
    long to = 4096L * TURN / 360 * power[i] / 100;
    noInterrupts();
    st[i].to = to;
    interrupts();
  } else if (spins(i)) return;     // 速さは plan() が見る
  else if (KIND[i] == 'S') servo[i].write(map(power[i], 0, 100, 0, 180));
#ifdef NEOPIXEL
  else if (KIND[i] == 'N') paint(power[i]);
#endif
  else if (KIND[i] == 'D') digitalWrite(OUT[i], power[i] >= 50 ? HIGH : LOW);
  else analogWrite(OUT[i], map(power[i], 0, 100, 0, 255));
}

void obey() {                      // 「o1:63」や「o1:63,o2:0」「c3:ff8800,o3:100」を読む
#ifdef NEOPIXEL
  int dyed = -1;
#endif
  for (char *p = strtok(line, ","); p; p = strtok(NULL, ",")) {
#ifdef NEOPIXEL
    if (p[0] == 'c' && p[2] == ':') {
      tint = strtoul(p + 3, NULL, 16);
      dyed = p[1] - '1';
    }
#endif
    if (p[0] != 'o' || p[2] != ':') continue;
    int i = p[1] - '1';
    if (i >= 0 && i < NO) {
      drive(i, atoi(p + 3));
      lastWord = millis();
    }
  }
#ifdef NEOPIXEL
  if (dyed >= 0 && dyed < NO && KIND[dyed] == 'N') paint(power[dyed]);
#endif
}

void tell() {                      // 出力と値の種類をアプリに知らせる「# out o1=pwm,o2=light」「# in b1=button」
  Serial.print(F("# out "));
  for (int i = 0; i < NO; i++) {
    if (i) Serial.print(',');
    Serial.print('o');
    Serial.print(i + 1);
    Serial.print('=');
    Serial.print(spins(i) ? F("stepper") : turns(i) ? F("stepangle") : KIND[i] == 'S' ? F("servo") : KIND[i] == 'L' ? F("light") : KIND[i] == 'D' ? F("switch") : KIND[i] == 'N' ? F("neopixel") : F("pwm"));
  }
  Serial.println();
  if (BUTTON[0] < 0) return;
  Serial.print(F("# in "));
  for (int i = 0; i < NB; i++) {
    if (i) Serial.print(',');
    Serial.print('b');
    Serial.print(i + 1);
    Serial.print(F("=button"));
  }
  Serial.println();
}

void setup() {
  Serial.begin(115200);
  for (int i = 0; i < NO; i++) {
    if (KIND[i] == 'S') servo[i].attach(OUT[i]);
    else if (isStep(i)) {
      for (byte k = 0; k < 4; k++) pinMode(OUT[i] + k, OUTPUT);
      coils(i, COIL[0]);           // はじめに少しだけ電気を流し、中の磁石をそろえる
      st[i].live = true;
      beginStep();
    }
#ifdef NEOPIXEL
    else if (KIND[i] == 'N') { strip.setPin(OUT[i]); strip.begin(); }
#endif
    else pinMode(OUT[i], OUTPUT);
    drive(i, 0);
  }
  for (int i = 0; i < NB; i++) if (BUTTON[i] >= 0) pinMode(BUTTON[i], INPUT_PULLUP);
  Wire.begin();
  Wire.setClock(400000);
#ifdef WIRE_HAS_TIMEOUT
  Wire.setWireTimeout(3000, true); // 線が外れても止まらないようにする
#endif
  delay(100);
  findImu();
  tell();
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
#ifdef NEOPIXEL
  showWhenCalm();
#endif

  static unsigned long lastPlan = 0;
  if (millis() - lastPlan >= 10) {
    lastPlan = millis();
    for (int i = 0; i < NO; i++) if (isStep(i)) plan(i);
  }

  // 0.5秒たよりがなければ、出力を止める（サーボと A は、最後に決めた角度のまま）
  if (millis() - lastWord > 500) {
    for (int i = 0; i < NO; i++) if (power[i] && KIND[i] != 'S' && !turns(i)) drive(i, 0);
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
    bool first = NS == 0;
    for (int i = 0; i < NB; i++) {
      if (BUTTON[i] < 0) continue;
      if (!first) Serial.print(',');
      first = false;
      Serial.print('b');
      Serial.print(i + 1);
      Serial.print(digitalRead(BUTTON[i]) == LOW ? F(":1") : F(":0")); // 押すと 1
    }
    if (imu) {
      sendImu(first);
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

// ひとりで動く：センサの値がしきい値をこえるか、ボタンを押したら、同じ番号の出力を動かす（アプリもパソコンもいらない）
#include <Servo.h>

// NeoPixel（WS2812 など）を使うときは、次の行の頭の // を消す。
// 先に、Arduino IDE の「ライブラリを管理」で Adafruit NeoPixel を入れておく
//#define NEOPIXEL
#ifdef NEOPIXEL
#include <Adafruit_NeoPixel.h>
#endif

// ---- ここを、つなぐ物に合わせて書きかえる ----
const int SENSOR[] = {A0, A1};     // センサをつなぐピン
const int NS = sizeof(SENSOR) / sizeof(SENSOR[0]);
const int BUTTON[] = {-1};         // ボタンをつなぐピン。使わないときは -1。ボタンは、ピンと GND の間に入れる
const int NB = sizeof(BUTTON) / sizeof(BUTTON[0]);
const int OUT[] = {5, 6};          // 出力のピン（～の印のピン）
const char KIND[] = {'P', 'L'};    // P＝強さ（モーター、ペルチェなど）、D＝入/切（リレーなど）、L＝LEDや明かり、
                                   // S＝サーボ、N＝NeoPixel（1本だけ）
// ステッピングモーターは、R＝回り続ける速さ、A＝角度。逆に回すときは小文字の r、a にする。
// ピンは続いた4本を使い、OUT には最初の番号だけを書く（8 なら、8・9・10・11番を IN1〜IN4 へ）
const int NO = sizeof(OUT) / sizeof(OUT[0]);
const int LIMIT = 500;             // この値をこえたら動かす（0〜1023）
const int BACK = 40;               // しきい値よりこれだけ下がったら止める
const int STRONG = 100;            // 動かすときの強さ（0〜100）
const int FAST = 800;              // ステッピングモーターのいちばん速い速さ（段／秒。約4096段で1回転）
const int TURN = 360;              // A のとき、100 で何度まで回すか
const int PIXELS = 16;             // NeoPixel の粒の数
// ------------------------------------------------

Servo servo[NO];
int power[NO];
bool on[NO], over[NO], push[NO];
unsigned long nextSend = 0;
#ifdef NEOPIXEL
Adafruit_NeoPixel strip(PIXELS, 6, NEO_GRB + NEO_KHZ800);
#endif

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

void drive(int i, int value) {
  power[i] = value;
  if (turns(i)) {
    long to = 4096L * TURN / 360 * value / 100;
    noInterrupts();
    st[i].to = to;
    interrupts();
  } else if (spins(i)) return;     // 速さは plan() が見る
  else if (KIND[i] == 'S') servo[i].write(map(value, 0, 100, 0, 180));
#ifdef NEOPIXEL
  else if (KIND[i] == 'N') {       // 全部の粒をオレンジ色に光らせる（赤 255、緑 90、青 0 がいちばん強いとき）
    strip.fill(strip.Color(255L * value / 100, 90L * value / 100, 0));
    strip.show();
  }
#endif
  else if (KIND[i] == 'D') digitalWrite(OUT[i], value >= 50);     // 50以上で入
  else analogWrite(OUT[i], map(value, 0, 100, 0, 255));
}

void setup() {
  Serial.begin(115200);
  for (int i = 0; i < NB; i++) if (BUTTON[i] >= 0) pinMode(BUTTON[i], INPUT_PULLUP);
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
}

void loop() {
  bool say = (long)(millis() - nextSend) >= 0;
  if (say) nextSend = millis() + 50;           // 1秒に20回、値を知らせる
  bool first = true;
  for (int i = 0; i < NS; i++) {
    int v = analogRead(SENSOR[i]);
    if (i < NO) over[i] = v > (over[i] ? LIMIT - BACK : LIMIT);
    if (say) {
      if (!first) Serial.print(',');
      first = false;
      Serial.print('s');
      Serial.print(i + 1);
      Serial.print(':');
      Serial.print(v);
    }
  }
  for (int i = 0; i < NB; i++) {
    if (BUTTON[i] < 0) continue;
    bool down = digitalRead(BUTTON[i]) == LOW;  // 押すと LOW
    if (i < NO) push[i] = down;
    if (say) {
      if (!first) Serial.print(',');
      first = false;
      Serial.print('b');
      Serial.print(i + 1);
      Serial.print(down ? F(":1") : F(":0"));
    }
  }
  if (say) Serial.println();
  for (int i = 0; i < NO; i++) {   // しきい値をこえている間と、ボタンを押している間、同じ番号の出力を動かす
    bool go = over[i] || push[i];
    if (go != on[i]) { on[i] = go; drive(i, go ? STRONG : 0); }
  }
  static unsigned long lastPlan = 0;
  if (millis() - lastPlan >= 10) {
    lastPlan = millis();
    for (int i = 0; i < NO; i++) if (isStep(i)) plan(i);
  }
}

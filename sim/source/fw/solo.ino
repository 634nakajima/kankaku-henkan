// ひとりで動く：センサの値がしきい値をこえたら、同じ番号の出力を動かす（アプリもパソコンもいらない）
#include <Servo.h>

// ---- ここを、つなぐ物に合わせて書きかえる ----
const int SENSOR[] = {A0, A1};     // センサをつなぐピン
const int NS = sizeof(SENSOR) / sizeof(SENSOR[0]);
const int OUT[] = {5, 6};          // 出力のピン（～の印のピン）
const char KIND[] = {'P', 'P'};    // P＝モーターやLED（強さ）、S＝サーボ（角度）
const int NO = sizeof(OUT) / sizeof(OUT[0]);
const int LIMIT = 500;             // この値をこえたら動かす（0〜1023）
const int BACK = 40;               // しきい値よりこれだけ下がったら止める
const int STRONG = 100;            // 動かすときの強さ（0〜100）
// ------------------------------------------------

Servo servo[NO];
bool on[NO];
unsigned long nextSend = 0;

void drive(int i, int value) {
  if (KIND[i] == 'S') servo[i].write(map(value, 0, 100, 0, 180));
  else analogWrite(OUT[i], map(value, 0, 100, 0, 255));
}

void setup() {
  Serial.begin(115200);
  for (int i = 0; i < NO; i++) {
    if (KIND[i] == 'S') servo[i].attach(OUT[i]);
    else pinMode(OUT[i], OUTPUT);
    drive(i, 0);
  }
}

void loop() {
  bool say = (long)(millis() - nextSend) >= 0;
  if (say) nextSend = millis() + 50;           // 1秒に20回、値を知らせる
  for (int i = 0; i < NS; i++) {
    int v = analogRead(SENSOR[i]);
    if (i < NO) {
      if (!on[i] && v > LIMIT) { on[i] = true; drive(i, STRONG); }
      if (on[i] && v < LIMIT - BACK) { on[i] = false; drive(i, 0); }
    }
    if (say) {
      if (i) Serial.print(',');
      Serial.print('s');
      Serial.print(i + 1);
      Serial.print(':');
      Serial.print(v);
    }
  }
  if (say) Serial.println();
}

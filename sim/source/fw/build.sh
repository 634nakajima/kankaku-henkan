#!/bin/bash
# スケッチを、Arduino IDE と同じ核・同じ設定（Uno, -Os）で組み立てる： build.sh 入力.cpp 出力名
set -e
A=/usr/share/arduino/hardware/arduino/avr; S=${SERVO:-$HOME/lib/servo/src}; P=${PIXEL:-$HOME/lib/neopixel/src}; O=$HOME/sim/obj; mkdir -p $O
F="-g0 -Os -w -ffunction-sections -fdata-sections -flto -mmcu=atmega328p -DF_CPU=16000000L -DARDUINO=10819 -DARDUINO_AVR_UNO -DARDUINO_ARCH_AVR -I$A/cores/arduino -I$A/variants/standard -I$A/libraries/Wire/src -I$S -I$P"
CX="-std=gnu++11 -fpermissive -fno-exceptions -fno-threadsafe-statics -Wno-error=narrowing"
if [ ! -f $O/core.a ]; then
  for f in $A/cores/arduino/*.c $A/libraries/Wire/src/utility/twi.c; do avr-gcc $F -std=gnu11 -fno-fat-lto-objects -c $f -o $O/$(basename $f).o; done
  for f in $A/cores/arduino/*.cpp $A/libraries/Wire/src/Wire.cpp $S/avr/Servo.cpp $P/Adafruit_NeoPixel.cpp; do avr-g++ $F $CX -c $f -o $O/$(basename $f).o; done
  for f in $A/cores/arduino/*.S; do avr-gcc $F -x assembler-with-cpp -c $f -o $O/$(basename $f).o; done
  avr-gcc-ar rcs $O/core.a $O/*.o
fi
avr-g++ $F $CX -c $1 -o $2.o ${EXTRA}
avr-gcc -w -Os -g -flto -fuse-linker-plugin -Wl,--gc-sections -mmcu=atmega328p -o $2.elf $2.o ${LINK} $O/core.a -lm
avr-objcopy -O ihex -R .eeprom $2.elf $2.hex; avr-size $2.elf | tail -1

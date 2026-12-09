CXX      := g++

CXXFLAGS := -std=c++23 -Wall -Wextra -Wpedantic \
            -O3 -fno-omit-frame-pointer \
            -Iinclude -Iexternal -g

CORE_SRC := \
	src/matrix.cpp \
	src/mul.cpp \
	src/sum.cpp

CORE_OBJ := $(CORE_SRC:.cpp=.o)

APP_TARGET := neural_networks
APP_SRC    := main.cpp
APP_OBJ    := $(APP_SRC:.cpp=.o)

.PHONY: all app clean

all: $(APP_TARGET)

$(APP_TARGET): $(CORE_OBJ) $(APP_OBJ)
	$(CXX) $(CXXFLAGS) $^ -o $@

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f \
		$(CORE_OBJ) \
		$(APP_OBJ) \
		$(APP_TARGET)

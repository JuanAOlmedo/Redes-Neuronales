CXX      := g++

CXXFLAGS := -std=c++23 -Wall -Wextra -Wpedantic \
            -O3 -fno-omit-frame-pointer \
            -Iinclude -Iexternal \
            -fsanitize=float-divide-by-zero -g

APP_TARGET := neural_networks
APP_SRC    := main.cpp
APP_OBJ    := $(APP_SRC:.cpp=.o)

.PHONY: all app clean

all: $(APP_TARGET)

$(APP_TARGET): $(APP_OBJ)
	$(CXX) $(CXXFLAGS) $^ -o $@

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f \
		$(APP_OBJ) \
		$(APP_TARGET)

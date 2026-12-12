CXX ?= clang++
SDL_CFLAGS := $(shell pkg-config --cflags sdl3)
SDL_LIBS   := $(shell pkg-config --libs sdl3)
FT_CFLAGS  := $(shell pkg-config --cflags freetype2)
FT_LIBS    := $(shell pkg-config --libs freetype2)
JPEG_CFLAGS := $(shell pkg-config --cflags libjpeg 2>/dev/null)
JPEG_LIBS   := $(shell pkg-config --libs libjpeg 2>/dev/null)
ifneq ($(strip $(JPEG_LIBS)),)
JPEG_CFLAGS += -DHAVE_LIBJPEG
endif

CXXFLAGS ?= -std=c++20 -O3 -Wall -Wextra -MMD -MP -Isrc -Ivendor/nogravity/include $(SDL_CFLAGS) $(FT_CFLAGS) $(JPEG_CFLAGS) -pthread
LDFLAGS := $(SDL_LIBS) $(FT_LIBS) $(JPEG_LIBS) -pthread

SRCS := \
	src/main.cpp \
	src/core/obj_loader.cpp \
	src/core/glb_loader.cpp \
	src/solver/boundary_rep.cpp \
	src/solver/nogravity_solver_adapter.cpp \
	src/solver/smoke_sim.cpp \
	src/render/tunnel_scene.cpp \
	src/render/font_atlas.cpp \
	src/render/gpu_renderer.cpp \
	src/ui/studio_ui.cpp \
	vendor/nogravity/src/core/thread_pool.cpp \
	vendor/nogravity/src/fluids/lbm.cpp \
	vendor/nogravity/src/fluids/aerodynamics.cpp

OBJS := $(patsubst %.cpp,build/obj/%.o,$(SRCS))
DEPS := $(OBJS:.o=.d)
TARGET := build/Venturi

-include $(DEPS)

.PHONY: all run smoke-test clean

all: $(TARGET)

build/obj/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(TARGET): $(OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(OBJS) -o $@ $(LDFLAGS)

run: $(TARGET)
	./$(TARGET)

smoke-test: $(TARGET)
	./$(TARGET) --smoke-test 8

clean:
	rm -rf build

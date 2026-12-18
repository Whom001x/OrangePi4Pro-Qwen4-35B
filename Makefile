CXX      := g++
CXXFLAGS := -O3 -g -std=c++20 -mcpu=cortex-a76+fp16+dotprod -ffast-math -fno-finite-math-only -Wall -Wextra -Wno-unused-parameter -pthread
LDFLAGS  := -pthread -luring -rdynamic

all: build/lamq_opi build/liblamq_opi.so

# Regenerate objects when any header changes after a checkout.
$(addprefix build/,lamq_kernels.o direct_io.o sdot_dense.o panel.o qwen4_engine.o qwen4_spec.o main.o lamq_capi.o): CXXFLAGS += -MMD -MP
-include $(wildcard build/*.d)

build:
	mkdir -p build

build/lamq_kernels.o: src/lamq_kernels.cpp src/lamq_kernels.hpp src/sdot_pairs.hpp src/fanout.hpp src/directdot.hpp src/fwht_fast.hpp | build
	$(CXX) $(CXXFLAGS) -fPIC -c $< -o $@

build/direct_io.o: src/direct_io.cpp src/direct_io.hpp src/lamq_kernels.hpp src/safetensors.hpp | build
	$(CXX) $(CXXFLAGS) -fPIC -c $< -o $@

build/sdot_dense.o: src/sdot_dense.cpp src/sdot_dense.hpp | build
	$(CXX) $(CXXFLAGS) -fPIC -c $< -o $@

build/panel.o: src/panel.cpp src/panel.hpp src/splitdot.hpp src/sdot_dense.hpp | build
	$(CXX) $(CXXFLAGS) -fPIC -c $< -o $@

build/pack_panel.so: pack_panel.cpp src/panel.hpp | build
	$(CXX) $(CXXFLAGS) -fPIC -shared $< -o $@

build/qwen4_engine.o: src/qwen4_engine.cpp src/qwen4_engine.hpp src/direct_io.hpp src/lamq_kernels.hpp src/safetensors.hpp src/sdot_dense.hpp | build
	$(CXX) $(CXXFLAGS) -fPIC -c $< -o $@

build/qwen4_spec.o: src/qwen4_spec.cpp src/dispatch.hpp src/trunk.hpp src/coverage.hpp src/affinity.hpp src/flow.hpp src/rankpack.hpp src/sdot_pairs.hpp src/twin.hpp src/lanes.hpp src/hetero.hpp src/qwen4_engine.hpp src/direct_io.hpp src/lamq_kernels.hpp src/safetensors.hpp src/sdot_dense.hpp src/sdot_tile.hpp src/gdn_commit.hpp | build
	$(CXX) $(CXXFLAGS) -fPIC -c $< -o $@

build/main.o: src/main.cpp src/rankpack.hpp src/sdot_pairs.hpp src/lanes.hpp src/hetero.hpp src/qwen4_engine.hpp src/sdot_dense.hpp src/panel.hpp src/direct_io.hpp src/lamq_kernels.hpp src/safetensors.hpp | build
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/lamq_capi.o: src/lamq_capi.cpp src/lamq_kernels.hpp | build
	$(CXX) $(CXXFLAGS) -fPIC -c $< -o $@

build/lamq_opi: build/lamq_kernels.o build/direct_io.o build/qwen4_engine.o build/qwen4_spec.o build/main.o build/sdot_dense.o build/panel.o
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

build/liblamq_opi.so: build/lamq_kernels.o build/lamq_capi.o
	$(CXX) -shared $(CXXFLAGS) $^ -o $@ -pthread

# Keep device-specific weights, OpenCL runtime and compiled NPU networks.
.PHONY: lanes tri clean
lanes: build/lanes/lanes.so
build/lanes/lanes.so: lanes.cpp | build
	mkdir -p build/lanes
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -fPIC -I. -shared $< -Lbuild/lanes/vnd/usr/lib -lPVROCL -lNBGlinker -lVIPhal -lcrypto -Wl,-rpath,'$$ORIGIN/vnd/usr/lib',--disable-new-dtags -o $@.new
	mv $@.new $@

tri: tri.cpp | build
	mkdir -p build/lanes
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -fPIC -I. -shared $< -Lbuild/lanes/vnd/usr/lib -lPVROCL -lNBGlinker -lVIPhal -lcrypto -Wl,-rpath,'$$ORIGIN/vnd/usr/lib',--disable-new-dtags -o build/lanes/lanes.so.new
	mv build/lanes/lanes.so.new build/lanes/lanes.so

clean:
	rm -f build/*.d build/*.o build/lamq_opi build/liblamq_opi.so build/pack_panel.so build/check_* build/replay

.PHONY: check-dense
build/check_gdn: check_gdn.cpp src/gdn_commit.hpp build/lamq_kernels.o
	$(CXX) $(CXXFLAGS) check_gdn.cpp build/lamq_kernels.o -o $@ -pthread

check-dense: build/check_dense
	./build/check_dense

build/check_dense: check_dense.cpp build/lamq_kernels.o build/sdot_dense.o
	$(CXX) $(CXXFLAGS) $^ -o $@ -pthread

build/check_tile: check_tile.cpp src/sdot_tile.hpp build/lamq_kernels.o build/sdot_dense.o
	$(CXX) $(CXXFLAGS) check_tile.cpp build/lamq_kernels.o build/sdot_dense.o -o $@ -pthread

.PHONY: check-fanout
check-fanout: build/check_fanout
	./build/check_fanout

build/check_fanout: check_fanout.cpp src/lamq_kernels.cpp src/lamq_kernels.hpp src/fanout.hpp src/sdot_pairs.hpp | build
	$(CXX) $(CXXFLAGS) -DLAMQ_FANOUT_REFERENCE check_fanout.cpp src/lamq_kernels.cpp -o $@ -pthread

.PHONY: check-pairs
check-pairs: build/check_pairs
	./build/check_pairs

build/check_pairs: check_pairs.cpp src/lamq_kernels.cpp src/lamq_kernels.hpp src/sdot_pairs.hpp src/fanout.hpp src/directdot.hpp src/fwht_fast.hpp | build
	$(CXX) $(CXXFLAGS) -DLAMQ_REFERENCE_PAIRS check_pairs.cpp src/lamq_kernels.cpp -o $@ -pthread

build/check_cold: check_cold.cpp build/direct_io.o build/lamq_kernels.o
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

build/replay: replay.cpp build/lamq_kernels.o build/direct_io.o build/qwen4_engine.o build/qwen4_spec.o build/sdot_dense.o build/panel.o
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

.PHONY: check-rankpack check-gdn check-tile mtp-plugin
build/check_rankpack: check_rankpack.cpp build/lamq_kernels.o build/sdot_dense.o build/panel.o
	$(CXX) $(CXXFLAGS) $^ -o $@ -pthread
check-rankpack: build/check_rankpack
	./build/check_rankpack
check-gdn: build/check_gdn
	./build/check_gdn
check-tile: build/check_tile
	./build/check_tile
mtp-plugin: build/accel/libmtp_fusion.so
build/accel/libmtp_fusion.so: accelerator/fuse_mtp.cpp | build
	mkdir -p build/accel
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -fPIC -I. -shared $< -Lbuild/accel/vnd/usr/lib -lPVROCL -lNBGlinker -lVIPhal -Wl,-rpath,'$$ORIGIN/vnd/usr/lib',--disable-new-dtags -o $@.new
	mv $@.new $@

// GPU time of one process, for the measurement tools here. Not a port.
//
// Every Metal client gets an AGXDeviceUserClient under the accelerator, tagged
// "pid N, name"; its AppUsage array accumulates GPU time in nanoseconds. This
// is what Activity Monitor's GPU column reads. A process may hold several
// clients, so they are summed.
//
// Read from outside or inside the process alike, without root. The counter
// goes with the client, so it reads 0 once the process has exited.

#pragma once

#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/types.h>

static uint64_t gpu_ns(pid_t pid) {
    io_iterator_t accels;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("IOAccelerator"), &accels)) return 0;
    char want[32];
    snprintf(want, sizeof want, "pid %d,", pid);
    uint64_t total = 0;
    io_object_t accel;
    while ((accel = IOIteratorNext(accels))) {
        io_iterator_t kids;
        if (IORegistryEntryGetChildIterator(accel, kIOServicePlane, &kids) == KERN_SUCCESS) {
            io_object_t kid;
            while ((kid = IOIteratorNext(kids))) {
                CFStringRef creator = IORegistryEntryCreateCFProperty(kid, CFSTR("IOUserClientCreator"), kCFAllocatorDefault, 0);
                char buf[128] = {0};
                if (creator && CFGetTypeID(creator) == CFStringGetTypeID())
                    CFStringGetCString(creator, buf, sizeof buf, kCFStringEncodingUTF8);
                if (creator) CFRelease(creator);
                if (strncmp(buf, want, strlen(want)) == 0) {
                    CFArrayRef usage = IORegistryEntryCreateCFProperty(kid, CFSTR("AppUsage"), kCFAllocatorDefault, 0);
                    if (usage && CFGetTypeID(usage) == CFArrayGetTypeID()) {
                        for (CFIndex i = 0; i < CFArrayGetCount(usage); i++) {
                            CFDictionaryRef d = CFArrayGetValueAtIndex(usage, i);
                            CFNumberRef t = CFDictionaryGetValue(d, CFSTR("accumulatedGPUTime"));
                            int64_t v = 0;
                            if (t && CFNumberGetValue(t, kCFNumberSInt64Type, &v)) total += (uint64_t) v;
                        }
                    }
                    if (usage) CFRelease(usage);
                }
                IOObjectRelease(kid);
            }
            IOObjectRelease(kids);
        }
        IOObjectRelease(accel);
    }
    IOObjectRelease(accels);
    return total;
}

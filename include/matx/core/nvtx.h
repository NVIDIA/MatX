////////////////////////////////////////////////////////////////////////////////
// BSD 3-Clause License
//
// Copyright (c) 2021, NVIDIA Corporation
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice, this
//    list of conditions and the following disclaimer.
//
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
//
// 3. Neither the name of the copyright holder nor the names of its
//    contributors may be used to endorse or promote products derived from
//    this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
// DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
// FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
// DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
// SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
// CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
// OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
/////////////////////////////////////////////////////////////////////////////////
#pragma once

#include <functional>
#include <cstddef>
#include <map>
#include <mutex>
#if !defined(MATX_DISABLE_STD_SOURCE_LOCATION) && __has_include(<source_location>)
#include <source_location>
#if defined(__cpp_lib_source_location) && __cpp_lib_source_location >= 201907L
#define MATX_HAS_STD_SOURCE_LOCATION 1
#endif
#endif
#ifndef MATX_HAS_STD_SOURCE_LOCATION
#define MATX_HAS_STD_SOURCE_LOCATION 0
#endif
#include <string>
#include <string_view>
#include <utility>
#include <nvtx3/nvToolsExt.h>
#ifdef MATX_NVTX_FLAGS
#include <nvtx3/nvToolsExtPayload.h>
#endif

namespace matx
{
namespace detail {
#if MATX_HAS_STD_SOURCE_LOCATION
using SourceLocation = std::source_location;
#define MATX_DETAIL_SOURCE_LOCATION() matx::detail::SourceLocation::current()
#else
class SourceLocation {
public:
  constexpr SourceLocation() noexcept = default;
  constexpr SourceLocation(const char *file, uint32_t line) noexcept
      : file_(file), line_(line) {}
  static constexpr SourceLocation current() noexcept { return {}; }
  constexpr const char *file_name() const noexcept { return file_; }
  constexpr uint32_t line() const noexcept { return line_; }
private:
  const char *file_ = "";
  uint32_t line_ = 0;
};
// Macros can capture their expansion site even without standard-library support.
#define MATX_DETAIL_SOURCE_LOCATION() matx::detail::SourceLocation(__FILE__, __LINE__)
#endif
} // namespace detail

/**
 * @brief levels of NVTX Logging. Lower level is more selective (prints less)
 *
 */
enum matx_nvxtLogLevels
{
  MATX_NVTX_LOG_NONE = 0,
  MATX_NVTX_LOG_USER = 1,
  MATX_NVTX_LOG_API = 2,
  MATX_NVTX_LOG_INTERNAL = 3,
  MATX_NVTX_LOG_ALL = 0xFFFFFF
};


const uint32_t NVTX_BLACK  = 0x000000;
const uint32_t NVTX_RED    = 0xFF0000;
const uint32_t NVTX_GREEN  = 0x00FF00;
const uint32_t NVTX_BLUE   = 0x0000FF;
const uint32_t NVTX_ORANGE = 0xFFA500;
const uint32_t NVTX_PURPLE = 0x800080;
const uint32_t NVTX_YELLOW = 0xFFFF00;
const uint32_t NVTX_TEAL   = 0x008080;
const uint32_t NVTX_PINK   = 0xFFC0CB;
const uint32_t NVTX_WHITE  = 0xFFFFFF;

static const int32_t nunNvtxColors = 10;
static uint32_t numNvtxTrackedRanges = 0;

/**
 * @brief automatic NVTX Colors
 *
 */
static const uint32_t nvtxColors[nunNvtxColors] = {
                                             NVTX_BLACK,
                                             NVTX_RED,
                                             NVTX_GREEN,
                                             NVTX_BLUE,
                                             NVTX_ORANGE,
                                             NVTX_PURPLE,
                                             NVTX_YELLOW,
                                             NVTX_TEAL,
                                             NVTX_PINK,
                                             NVTX_WHITE
                                             };

// Retained for source compatibility; range colors no longer use this counter.
inline uint64_t                      curColorIdx;
inline std::map< int, nvtxRangeId_t> nvtx_eventMap;   ///< map of currently active NVTX ranges
inline std::mutex                    nvtx_memory_mtx; ///< Mutex protecting updates from map

inline matx_nvxtLogLevels globalNvtxLevel = matx_nvxtLogLevels::MATX_NVTX_LOG_API;
inline nvtxDomainHandle_t matxDomain = nvtxDomainCreateA("MatX");

namespace detail {
// Fixed FNV-1a encoding, independent of std::hash, execution order, and endianness.
inline uint32_t nvtx_source_color(std::string_view file, uint32_t line,
    std::string_view text)
{
  uint32_t hash = 2166136261u;
  const auto mix = [&hash](uint8_t byte) { hash = (hash ^ byte) * 16777619u; };
  for (unsigned char byte : file) { mix(byte); }
  mix(0);
  for (unsigned int shift = 0; shift < 32; shift += 8) {
    mix(static_cast<uint8_t>(line >> shift));
  }
  for (unsigned char byte : text) { mix(byte); }
  // Keep channels away from black and white, with fully opaque ARGB alpha.
  const auto channel = [hash](unsigned int shift) {
    return 64u + ((hash >> shift) & 0xffu) % 160u;
  };
  return 0xff000000u | (channel(0) << 16) | (channel(8) << 8) | channel(16);
}
} // namespace detail

#ifdef MATX_NVTX_FLAGS
namespace detail {
struct NvtxSourcePayload {
  nvtxStringHandle_t file;
  uint32_t line;
};

inline uint64_t nvtx_source_schema()
{
  static const uint64_t id = [] {
    nvtxPayloadSchemaEntry_t entries[2]{};
    entries[0].type = NVTX_PAYLOAD_ENTRY_TYPE_NVTX_REGISTERED_STRING_HANDLE;
    entries[0].name = "file";
    entries[0].offset = offsetof(NvtxSourcePayload, file);
    entries[1].type = NVTX_PAYLOAD_ENTRY_TYPE_UINT32;
    entries[1].name = "line";
    entries[1].offset = offsetof(NvtxSourcePayload, line);
    nvtxPayloadSchemaAttr_t attr{};
    attr.fieldMask = NVTX_PAYLOAD_SCHEMA_ATTR_FIELD_NAME |
        NVTX_PAYLOAD_SCHEMA_ATTR_FIELD_TYPE |
        NVTX_PAYLOAD_SCHEMA_ATTR_FIELD_ENTRIES |
        NVTX_PAYLOAD_SCHEMA_ATTR_FIELD_NUM_ENTRIES |
        NVTX_PAYLOAD_SCHEMA_ATTR_FIELD_STATIC_SIZE;
    attr.name = "source location";
    attr.type = NVTX_PAYLOAD_SCHEMA_TYPE_STATIC;
    attr.entries = entries;
    attr.numEntries = 2;
    attr.payloadStaticSize = sizeof(NvtxSourcePayload);
    return nvtxPayloadSchemaRegister(matxDomain, &attr);
  }();
  return id;
}
} // namespace detail
#endif

//////  macros to ensure custom variable names for every call  ////////
#define MATX_CONCAT(a, b) MATX_CONCAT_INNER(a, b)
#define MATX_CONCAT_INNER(a, b) a ## b

#define MATX_UNIQUE_NAME(base) MATX_CONCAT(base, __COUNTER__)
///////////////////////////////////////////////////////////////////////


////////////             Enable NVTX Macros          /////////////////

#ifdef MATX_NVTX_FLAGS

  #define MATX_NVTX_START_SOURCE(message, level, loc) \
    matx::NvtxEvent MATX_UNIQUE_NAME(nvtxFlag_)(__FUNCTION__, message, level, -1, &loc);

  ///\todo update to use C++20 runtime fucntion for actual call location
  /// https://en.cppreference.com/w/cpp/utility/source_location
  #define MATX_NVTX_1( message ) matx::NvtxEvent MATX_UNIQUE_NAME(nvtxFlag_)( __FUNCTION__, message );
  #define MATX_NVTX_2( message, nvtxLevel ) matx::NvtxEvent MATX_UNIQUE_NAME(nvtxFlag_)( __FUNCTION__, message, nvtxLevel );

  #define MATX_NVTX_X(x,A,B,FUNC, ...)  FUNC

  // The macro that the programmer uses
  #define MATX_NVTX_START(...)  MATX_NVTX_X(,##__VA_ARGS__,\
                                MATX_NVTX_2(__VA_ARGS__),\
                                MATX_NVTX_1(__VA_ARGS__)\
                                )

                           
  #define MATX_NVTX_RANGE_1( message ) matx::autoCreateNvtxEvent(__FUNCTION__, message, matx::MATX_NVTX_LOG_USER, MATX_DETAIL_SOURCE_LOCATION() );
  #define MATX_NVTX_RANGE_2( message, nvtxLevel ) matx::autoCreateNvtxEvent(__FUNCTION__, message, nvtxLevel, MATX_DETAIL_SOURCE_LOCATION() );
  #define MATX_NVTX_RANGE_3( message, nvtxLevel, id) matx::NvtxEvent MATX_UNIQUE_NAME(nvtxFlag_)( __FUNCTION__, message, nvtxLevel, id, MATX_DETAIL_SOURCE_LOCATION() );
  
  #define MATX_NVTX_RANGE_X(x,A,B,C,FUNC, ...)  FUNC 
  
  #define MATX_NVTX_START_RANGE(...)   MATX_NVTX_RANGE_X(,##__VA_ARGS__,\
                                       MATX_NVTX_RANGE_3(__VA_ARGS__),\
                                       MATX_NVTX_RANGE_2(__VA_ARGS__),\
                                       MATX_NVTX_RANGE_1(__VA_ARGS__)\
                                       )
                                       
  #define MATX_NVTX_END_RANGE( id ) matx::endEvent( id );

  #define MATX_NVTX_SET_LOG_LEVEL( nvtxLevel ) matx::setNVTXLogLevel( nvtxLevel );
  

////////////             Disable NVTX Macros          /////////////////
#else

  #define MATX_NVTX_START_SOURCE(message, level, loc)

  #define MATX_NVTX_1( message );
  #define MATX_NVTX_2( message, customId );

  #define MATX_NVTX_X(x,A,B,FUNC, ...)  FUNC

  // The macro that the programmer uses
  #define MATX_NVTX_START(...)    MATX_NVTX_X(,##__VA_ARGS__,\
                                  MATX_NVTX_2(__VA_ARGS__),\
                                  MATX_NVTX_1(__VA_ARGS__)\
                                  )


  #define MATX_NVTX_RANGE_1( message ) 0;
  #define MATX_NVTX_RANGE_2( message, nvtxLevel ) 0;
  #define MATX_NVTX_RANGE_3( message, nvtxLevel, id);

  #define MATX_NVTX_RANGE_X(x,A,B,C,FUNC, ...)  FUNC 
  
  #define MATX_NVTX_START_RANGE(...)   MATX_NVTX_RANGE_X(,##__VA_ARGS__,\
                                       MATX_NVTX_RANGE_3(__VA_ARGS__),\
                                       MATX_NVTX_RANGE_2(__VA_ARGS__),\
                                       MATX_NVTX_RANGE_1(__VA_ARGS__)\
                                       )

  #define MATX_NVTX_END_RANGE( id );

  #define MATX_NVTX_SET_LOG_LEVEL( nvtxLevel );
  

#endif
////////////////////////////////////////////////////////////////////////////////


////////////////////////////////////////////////////////////////////////////////
///
///\brief Utility Function to get a unique ID for an NVTX range
///
////////////////////////////////////////////////////////////////////////////////
[[maybe_unused]] static int getNVTX_Range_ID( )
{
  [[maybe_unused]] std::unique_lock lck(nvtx_memory_mtx);
    
  int newID = ++numNvtxTrackedRanges;
  auto foundIter = nvtx_eventMap.find( newID );
  
  while(foundIter != nvtx_eventMap.end())
  {
    newID = ++numNvtxTrackedRanges;
    foundIter = nvtx_eventMap.find( newID );
  }
  
  return newID;
}


////////////////////////////////////////////////////////////////////////////////
///
///\brief Utility Function to set Global Log Level. should be called through the
///       MATX_NVTX_SET_LOG_LEVEL macro with the same parameters
///
////////////////////////////////////////////////////////////////////////////////
[[maybe_unused]] static void setNVTXLogLevel( matx_nvxtLogLevels newNVTXLevel)
{
  [[maybe_unused]] std::unique_lock lck(nvtx_memory_mtx);  
  globalNvtxLevel = newNVTXLevel;
}

////////////////////////////////////////////////////////////////////////////////
///
///\brief fucntion wrapping NVTX management for automatic creation/deletion
///       MATX_NVTX_START or MATX_NVTX_START_RANGE macro with the same parameters
///
////////////////////////////////////////////////////////////////////////////////
[[maybe_unused]] static void registerEvent( int registerId, nvtxRangeId_t eventId )
{
  [[maybe_unused]] std::unique_lock lck(nvtx_memory_mtx);

  std::pair< int, nvtxRangeId_t > newPair( registerId, eventId );
  nvtx_eventMap.insert(newPair);
}


////////////////////////////////////////////////////////////////////////////////
///
///\brief fucntion wrapping NVTX management for automatic creation/deletion
///       MATX_NVTX_END_RANGE macro with the same parameters
///
////////////////////////////////////////////////////////////////////////////////
[[maybe_unused]] static void endEvent( int id )
{
  [[maybe_unused]] std::unique_lock lck(nvtx_memory_mtx);

  auto foundIter = nvtx_eventMap.find( id );

  if( foundIter != nvtx_eventMap.end())
  {
    nvtxRangeEnd(foundIter->second);
    nvtx_eventMap.erase( foundIter );
  }
}

////////////////////////////////////////////////////////////////////////////////
///
///\brief Class wrapping NVTX management for automatic creation/deletion
///
////////////////////////////////////////////////////////////////////////////////
class NvtxEvent
{
  public:

  ////////////////////////////////////////////////////////////////////////////////
  ///
  ///\brief ctor
  ///
  ///\param functionName name of calling function, only used if no message is provided;
  ///                    is auto-populated from macro
  ///\param message      custom message/name for range defaults to ""
  ///                    which uses function name instead
  ///\param nvtxLevel    level of NVTX events to use higher number reduces scope
  ///\param registerId   customID (integer) used to reference ranges you wish to manually end
  ///\param source       optional caller location attached as structured payload attributes
  ///\param colorSource  caller location used for color when no payload location is supplied

  ///
  ////////////////////////////////////////////////////////////////////////////////
  NvtxEvent( std::string functionName, std::string message="",  matx_nvxtLogLevels nvtxLevel = matx_nvxtLogLevels::MATX_NVTX_LOG_USER, int registerId = -1,
      const detail::SourceLocation *source = nullptr,
      detail::SourceLocation colorSource = detail::SourceLocation::current() )
  {
    userHandle_ = -1;
    persistent_ = false;

    if( nvtxLevel > globalNvtxLevel )
    {
      return;
    }
    
    nvtxEventAttributes_t eventAttrib{};

    // default event info
    eventAttrib.version     = NVTX_VERSION;
    eventAttrib.size        = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
    eventAttrib.colorType   = NVTX_COLOR_ARGB;
    eventAttrib.messageType = NVTX_MESSAGE_TYPE_ASCII;

    const auto &location = source != nullptr ? *source : colorSource;
    eventAttrib.color = detail::nvtx_source_color(location.file_name(), location.line(),
        message.empty() ? functionName : message);

    // set message, if no message provided use the calling funciton as name
    if( message != "" )
    {
      eventAttrib.message.ascii = message.c_str();
    }
    else
    {
      eventAttrib.message.ascii =  functionName.c_str();
    }

    persistent_ = false;

#ifdef MATX_NVTX_FLAGS
    detail::NvtxSourcePayload sourcePayload{};
    nvtxPayloadData_t payloadData{};
    if (source != nullptr && source->line() != 0 && source->file_name()[0] != '\0') {
      sourcePayload.file = nvtxDomainRegisterStringA(matxDomain, source->file_name());
      sourcePayload.line = source->line();
      NVTX_PAYLOAD_EVTATTR_SET_DATA(eventAttrib, &payloadData,
          detail::nvtx_source_schema(), &sourcePayload, sizeof(sourcePayload));
    }
#endif
    
    // save the id
    rangeId_ = nvtxDomainRangeStartEx(matxDomain, &eventAttrib);
    userHandle_ = registerId;
    
    // if register with global map
    if( registerId >= 0 )
    {
      persistent_ = true;
      registerEvent( registerId, rangeId_ );
    }

  }

  // Pass a location value from macros without taking the address of a temporary.
  NvtxEvent(std::string functionName, std::string message, matx_nvxtLogLevels level,
      int registerId, detail::SourceLocation source)
      : NvtxEvent(std::move(functionName), std::move(message), level, registerId, &source)
  {
  }

  NvtxEvent( [[maybe_unused]] int invalidClass )
  {     
    userHandle_ = -1;
    persistent_ = false;
    return;
  }

  ////////////////////////////////////////////////////////////////////////////////
  ///
  ///\brief dtor
  ///
  ////////////////////////////////////////////////////////////////////////////////
  ~NvtxEvent( )
  {
    if( !persistent_ )
    {  
      if(userHandle_ != -1)
      {
        endEvent( userHandle_ );
      }
      else
      {
        nvtxRangeEnd(rangeId_);
      }
    }
    
  }

  nvtxRangeId_t  rangeId_ = 0;    // id of the nvtxRange 
  int            userHandle_; // user provided handle to this event
  bool           persistent_; // if the nvtx range lives beyond the life of the NvtxEvent Class's scope
};

////////////////////////////////////////////////////////////////////////////////
///
///\brief Utility Function to create an NVTX range with a unique ID and return it
///
////////////////////////////////////////////////////////////////////////////////
[[maybe_unused]] static int autoCreateNvtxEvent(std::string functionName, std::string message="",  matx_nvxtLogLevels nvtxLevel = matx_nvxtLogLevels::MATX_NVTX_LOG_USER,
    detail::SourceLocation source = detail::SourceLocation::current())
{
  int newID = matx::getNVTX_Range_ID();
  
  [[maybe_unused]] matx::NvtxEvent MATX_UNIQUE_NAME(nvtxFlag_)( functionName, message, nvtxLevel, newID, &source );
  
  return newID;
  
}

} // end matx namespace
